"""Read Sapphirine's public index, then screen its report and slide PDFs without executing project code."""
from __future__ import annotations

import argparse
from collections import Counter
from datetime import date
from concurrent.futures import ThreadPoolExecutor
import csv
from hashlib import sha256
import json
from pathlib import Path
import re
from tempfile import NamedTemporaryFile
import threading
import time

import pymupdf
import requests
from bs4 import BeautifulSoup

FOLDER = Path(__file__).resolve().parents[1] / "docs/course"
CATALOG = "https://www.ee.columbia.edu/~cylin/course/bigdata/projects/"
ARCHIVE = "https://www.graphen.ai/course/bigdata"
INFO = "https://www.graphen.ai/cgi-bin/bigdata/"
TOPICS = {
    "electricity": r"\belectricity\b|\belectric power\b|smart grid|smart meters?",
    "renewables": r"renewable energ|solar (irradi|insolat|panel|power|plant|energ)|wind (farm|turbine|power|energ)|photovoltaic",
    "energy demand": r"(electricity|energy|power) (demand|consumption)|load forecast",
    "electricity price": r"(electricity|power|electric|energy|wholesale) pric|locational marginal pric",
    "retail tariff": r"electricity tariff|retail tariff|electricity rat(es|ing)|time.of.use pric|real.time electricity pric",
    "bill protection": r"bill protection|bill cap|customer rebate|bill guarantee",
    "weather": r"weather forecast|weather condition|weather data|ambient temperature|meteorological",
    "consumer response": r"demand response|load shift|appliance schedul",
    "finance": r"stock (pric|return|market)|portfolio optim|credit risk|algorithmic trad|trading strateg",
}
PRIMARY = ("electricity price", "retail tariff", "energy demand", "renewables", "consumer response")
LITERATURE = re.compile(r"\n\s*(?:[IVX0-9.]+\s+)?(?:REFERENCES|BIBLIOGRAPHY)\s*(?=\n)")
thread_state = threading.local()
throttle = threading.Lock()
next_request = 0.0


def find_topics(text):
    return [term for term, regex in TOPICS.items() if re.search(regex, text, re.I)]


def jsonp(raw):
    raw = raw[raw.index("(") + 1:raw.rindex(")")]
    while True:
        try:
            return json.loads(raw, strict=False)["projects"]
        except json.JSONDecodeError as exc:
            # The published callback quotes a handful of TeX-style percent signs.
            if exc.msg != "Invalid \\escape":
                raise
            raw = raw[:exc.pos] + raw[exc.pos + 1:]


def get(url):
    global next_request
    # Share at most five request starts per second across the four download workers.
    with throttle:
        wait = next_request - time.monotonic()
        if wait > 0:
            time.sleep(wait)
        next_request = time.monotonic() + .2
    if not hasattr(thread_state, "session"):
        thread_state.session = requests.Session()
        thread_state.session.headers["User-Agent"] = "EECS6893-archive-review/1.0 (academic project inventory)"
    return thread_state.session.get(url, timeout=(12, 75), stream=True)


def csv_file(path, rows):
    with path.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def norm(pid):
    m = re.fullmatch(r"(20\d{4})-(\d+)", str(pid).strip())
    return f"{m[1]}-{int(m[2])}" if m else None


def read_index(html, cache):
    source = BeautifulSoup(html.read_bytes(), "html.parser")
    mapped = []
    for tr in source.select("#projectlist tr"):
        cells = tr.find_all("td", recursive=False)
        if len(cells) == 3:
            mapped.append(tuple(x.get_text(" ", strip=True) for x in cells))
    if not mapped:
        raise ValueError("Supply the rendered public catalog saved by a browser (Webpage, Complete).")
    data = {}
    for name in ["getbafinalprojectdata", "getbafinalprojectreportdata"]:
        adjacent = html.parent / (html.stem + "_files") / name
        if adjacent.is_file():
            raw = adjacent.read_text()
        else:
            r = requests.get(INFO + name, timeout=25)
            r.raise_for_status()
            raw = r.content.decode("utf-8", errors="replace")
        data[name] = jsonp(raw)
    detail, reports = ({r["pid"]: r for r in data[n]} for n in data)
    normalized_detail = {norm(r["pid"]): r for r in data["getbafinalprojectdata"] if norm(r["pid"])}
    index = []
    for pid, title, category in mapped:
        rec = detail.get(pid, {})
        mark = "exact" if rec else "missing"
        if not rec and norm(pid) in normalized_detail:
            rec = normalized_detail[norm(pid)]
            mark = "numeric ID match"
        registered = reports.get(pid, {})
        text = " ".join(str(rec.get(k, "")) for k in ["description", "dataset", "analytics", "language"])
        cache_text = cache / "text" / f"{pid}-metadata.txt"
        cache_text.write_text(text)
        name = registered.get("githubname", "").strip()
        if re.fullmatch(r"[A-Za-z0-9._-]+", name):
            repo = "https://github.com/Sapphirine/" + name
        elif name.startswith(("https://github.com/", "http://github.com/")):
            repo = name.replace("http://", "https://")
        else:
            repo = ""
        idx = {"project_id": pid, "term": pid[:6], "course_series": "fall" if pid[4:6] == "12" else "spring",
               "catalog_title": title, "catalog_category": category, "detail_record": mark,
               "detail_words": len(text.split()), "registration_record": bool(registered), "registered_repository": repo,
               "metadata_topics": " | ".join(find_topics(title + " " + text))}
        index.append(idx)
    return index


def document(task):
    pid, kind, cache = task
    key = f"{pid}-{kind}"
    status = cache / "documents" / (key + ".json")
    if status.exists():
        return json.loads(status.read_text())
    url = f"{ARCHIVE}/{kind}/{pid}.pdf"
    base = {"project_id": pid, "kind": kind, "url": url, "status": "", "pages": 0, "words": 0,
            "bytes": 0, "sha256": "", "topics": ""}
    for attempt in range(3):
        try:
            with get(url) as r:
                if r.status_code in [429, 502, 503, 504]:
                    r.raise_for_status()
                if r.status_code != 200:
                    base["status"] = f"HTTP {r.status_code}"
                    break
                blocks = iter(r.iter_content(131072))
                first = next(blocks, b"")
                if not first[:1024].lstrip().startswith(b"%PDF-"):
                    base["status"] = "HTML/other"
                    break
                # Use a transient file for extraction and discard the publisher's original.
                count = len(first)
                checksum = sha256(first)
                with NamedTemporaryFile(suffix=".pdf") as pdf:
                    pdf.write(first)
                    for block in blocks:
                        count += len(block)
                        checksum.update(block)
                        pdf.write(block)
                    pdf.flush()
                    with pymupdf.open(pdf.name) as doc:
                        texts = [p.get_text(sort=True) for p in doc]
                txt = "\n".join(texts)
                (cache / "text" / (key + ".txt")).write_text(txt)
                base.update(pages=len(texts), bytes=count, words=len(txt.split()), sha256=checksum.hexdigest(),
                            status="text extracted" if len(txt.split()) >= 30 else "image/sparse PDF",
                            topics=" | ".join(find_topics(LITERATURE.split(txt, 1)[0])))
                break
        except (requests.RequestException, RuntimeError, ValueError, OSError) as error:
            base["status"] = "retrieval/parse error: " + type(error).__name__
            if attempt < 2:
                time.sleep(2 ** attempt)
    status.write_text(json.dumps(base))
    return base


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--catalog-html", type=Path, required=True)
    parser.add_argument("--cache", type=Path, required=True, help="Private temporary cache; original PDFs are discarded")
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--output", type=Path, default=FOLDER)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    for name in ["text", "documents"]:
        (args.cache / name).mkdir(exist_ok=True, parents=True)
    index = read_index(args.catalog_html, args.cache)
    assets = args.catalog_html.parent / (args.catalog_html.stem + "_files")
    sources = [(args.catalog_html, "browser-rendered HTML (Chrome Save Page Complete)"),
               (assets / "file.json", CATALOG + "file.json"),
               (assets / "getbafinalprojectdata", INFO + "getbafinalprojectdata"),
               (assets / "getbafinalprojectreportdata", INFO + "getbafinalprojectreportdata")]
    hashes = {}
    for file, label in sources:
        if file.is_file():
            raw = file.read_bytes()
            hashes[label] = {"bytes": len(raw), "sha256": sha256(raw).hexdigest()}
    snapshot = {"access_date": date.today().isoformat(), "catalog_url": CATALOG, "source_hashes": hashes}
    (args.output / "catalog-snapshot.json").write_text(json.dumps(snapshot, indent=2) + "\n")
    # Inspect the energy/pricing candidates early, then complete both artifacts for every listed ID.
    priority = sorted(index, key=lambda row: not any(t in row["metadata_topics"] for t in PRIMARY))
    jobs = [(r["project_id"], k, args.cache) for r in priority for k in ["reports", "slides"]]
    with ThreadPoolExecutor(max_workers=min(max(args.workers, 1), 4)) as pool:
        documents = []
        for count, row in enumerate(pool.map(document, jobs), start=1):
            documents.append(row)
            if count % 100 == 0:
                print(f"Checked {count}/{len(jobs)} report and slide links.", flush=True)
    lookup = {(d["project_id"], d["kind"]): d for d in documents}
    for row in index:
        for kind in ["reports", "slides"]:
            d = lookup[(row["project_id"], kind)]
            row[kind + "_coverage"] = d["status"]
            row[kind + "_pages"] = d["pages"]
    csv_file(args.output / "project-inventory.csv", index)
    csv_file(args.output / "project-documents.csv", sorted(documents, key=lambda d: (d["project_id"], d["kind"])))
    print(Counter(d["status"] for d in documents))


if __name__ == "__main__":
    main()
