"""Check catalog fallback slides and image-only PDFs, inventory the cover demo, summarize coverage."""
import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
import csv
from hashlib import sha256
from io import BytesIO
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
from tempfile import NamedTemporaryFile
from xml.etree import ElementTree
from zipfile import ZipFile

import pymupdf

from review_course_projects import ARCHIVE, FOLDER, csv_file, document, find_topics, get

METHODS = {
    "association/rules": r"association rule|apriori|frequent (itemset|pattern)",
    "Bayesian": r"na.ve bayes|bayesian",
    "clusters": r"k.?means|hierarchical cluster|density.based cluster|dbscan|spectral cluster",
    "econometric series": r"\b(arima|sarima|garch|var model)\b",
    "ensemble trees": r"random forest|gradient boost|xgboost|lightgbm",
    "graphs": r"graph neural|pagerank|graph database|network centrality|knowledge graph",
    "linear models": r"linear regression|logistic regression|ridge regression|lasso regression",
    "neural networks": r"neural network|long short.term memory|\b(lstm|cnn|bilstm)\b",
    "optimization": r"linear program|mixed.integer|genetic algorithm|constrained optimization",
    "recommendation": r"collaborative filter|matrix factori[sz]ation|recommender system",
    "reinforcement learning": r"reinforcement learning|policy gradient|q.learning",
    "retrieval/language models": r"\b(transformer|llm|rag|bert|gpt)\b|retrieval.augmented",
    "Spark/Hadoop": r"\b(spark|hadoop|pyspark|mapreduce)\b",
    "time series": r"time.series|timeseries|temporal forecast",
}


def alternate(task):
    row, cache = task
    pid = row["project_id"]
    kind = row["kind"]
    source = row["url"]
    name = "ocr_" + kind if row["status"] == "image/sparse PDF" else "alternate_deck"
    status_file = cache / "documents-extra" / f"{pid}-{name}.json"
    if status_file.exists():
        return json.loads(status_file.read_text())
    record = {"project_id": pid, "role": name, "status": "", "url": "", "pages": 0, "words": 0, "sha256": "", "topics": ""}
    text = ""
    if name.startswith("ocr"):
        command = shutil.which("tesseract")
        if command:
            with get(source) as response:
                response.raise_for_status()
                data = response.content
            record["url"] = source
            record["sha256"] = sha256(data).hexdigest()
            with pymupdf.open(stream=data, filetype="pdf") as pdf:
                record["pages"] = len(pdf)
                for pg in pdf:
                    pix = pg.get_pixmap(matrix=pymupdf.Matrix(1.5, 1.5), alpha=False)
                    proc = subprocess.run([command, "stdin", "stdout", "-l", "eng", "--psm", "3"],
                                          input=pix.tobytes("png"), capture_output=True, check=True,
                                          env=dict(os.environ, OMP_THREAD_LIMIT="1"))
                    text += proc.stdout.decode("utf-8", errors="replace") + "\n"
            record["status"] = "OCR of all pages"
        else:
            record["status"] = "tesseract unavailable"
    else:
        # The site offers both PowerPoint formats as its alternate download links.
        for extension in ["pptx", "ppt"]:
            url = f"{ARCHIVE}/pptslides/{pid}.{extension}"
            with get(url) as response:
                if response.status_code != 200:
                    continue
                data = response.content
            if extension == "pptx" and data.startswith(b"PK"):
                with ZipFile(BytesIO(data)) as package:
                    slides = [f for f in package.namelist() if re.fullmatch(r"ppt/slides/slide\d+\.xml", f)]
                    record["pages"] = len(slides)
                    for slide in slides:
                        root = ElementTree.fromstring(package.read(slide))
                        text += " ".join(n.text or "" for n in root.iter() if n.tag.endswith("}t")) + "\n"
                record["status"] = "PPTX text extracted"
            elif extension == "ppt" and data.startswith(bytes.fromhex("d0cf11e0")):
                if shutil.which("catppt"):
                    with NamedTemporaryFile(suffix=".ppt") as tmp:
                        tmp.write(data)
                        tmp.flush()
                        process = subprocess.run(["catppt", "-d", "utf-8", tmp.name], capture_output=True)
                        text = process.stdout.decode(errors="replace")
                record["status"] = "PPT text extracted" if text.strip() else "binary PPT accessible"
            else:
                continue
            record.update(url=url, sha256=sha256(data).hexdigest())
            break
        if not record["status"]:
            record["status"] = "neither linked PPTX nor PPT available"
    record["words"] = len(text.split())
    record["topics"] = " | ".join(find_topics(text))
    if text:
        (cache / "text" / f"{pid}-{name}.txt").write_text(text)
    status_file.write_text(json.dumps(record))
    return record


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--cache", type=Path, required=True)
    p.add_argument("--output", type=Path, default=FOLDER)
    args = p.parse_args()
    cache, output = args.cache, args.output
    (cache / "documents-extra").mkdir(exist_ok=True)
    data = [json.loads(p.read_text()) for p in sorted((cache / "documents").glob("*.json"))]
    # The catalog landing screen embeds the last 2015 deck even though its ID is absent
    # from the selectable table. Keep it separately to preserve the catalog denominator.
    demo = [document(("201512-78", k, cache)) for k in ["reports", "slides"]]
    csv_file(output / "catalog-featured-demo.csv", demo)
    data = [d for d in data if d["project_id"] != "201512-78"]
    jobs = [d for d in data if d["status"] == "image/sparse PDF" or
            (d["kind"] == "slides" and d["status"] != "text extracted")]
    with ThreadPoolExecutor(3) as pool:
        extra = list(pool.map(alternate, [(job, cache) for job in jobs]))
    if extra:
        csv_file(output / "project-alternates.csv", extra)
    with (output / "project-inventory.csv").open() as f:
        index = list(csv.DictReader(f))
    by_project = {r["project_id"]: r for r in index}
    for pid, row in by_project.items():
        corpus = " ".join(file.read_text(errors="replace") for file in (cache / "text").glob(pid + "-*.txt"))
        row["methods_mentioned"] = " | ".join(k for k,v in METHODS.items() if re.search(v, corpus, re.I))
        row["content_topics"] = " | ".join(find_topics(corpus))
        row["extra_coverage"] = " | ".join(item["status"] for item in extra if item["project_id"] == pid)
    csv_file(output / "project-inventory.csv", index)
    stats = {"selected_entries": len(index), "unique_ids": len(by_project),
             "terms": dict(sorted(Counter(r["term"] for r in index).items())),
             "title_missing": sum(not r["catalog_title"] for r in index),
             "detail_records": dict(Counter(r["detail_record"] for r in index)),
             "pdf_checks": len(data), "pdf_coverage": dict(Counter(r["status"] for r in data)),
             "report_coverage": dict(Counter(r["status"] for r in data if r["kind"] == "reports")),
             "slide_coverage": dict(Counter(r["status"] for r in data if r["kind"] == "slides")),
             "pdf_pages": sum(r["pages"] for r in data), "pdf_input_bytes": sum(r["bytes"] for r in data),
             "titles_with_either_pdf": len({r["project_id"] for r in data if r["pages"]}),
             "alternates": dict(Counter(r["status"] for r in extra))}
    (output / "archive-coverage.json").write_text(json.dumps(stats, indent=2) + "\n")
    print(json.dumps(stats, indent=2))


if __name__ == "__main__":
    main()
