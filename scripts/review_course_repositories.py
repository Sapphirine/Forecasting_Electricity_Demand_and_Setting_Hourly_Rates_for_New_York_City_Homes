"""Cross-check the published repository register, independently from the Sapphirine catalog totals."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import csv
from hashlib import sha256
import json
from pathlib import Path
import re
from urllib.parse import quote

import requests
import pymupdf

from review_course_projects import FOLDER, csv_file, get, norm, read_index


def validate_repository_copies(output, repos, cache):
    """Check branch-root README and project PDFs where catalog links returned no PDF."""
    with (output / "project-inventory.csv").open() as f:
        primary = list(csv.DictReader(f))
    missing = [r for r in primary if r["reports_pages"] == "0" or r["slides_pages"] == "0"]
    def words(s):
        return re.findall("[a-z0-9]+", s.lower())
    checks = []
    for project in missing:
        pid = project["project_id"]
        for repo in repos:
            if pid in repo["registered_catalog_ids"].split(" | "):
                basis = "registered URL"
            elif repo["catalog_id_matching_name"] == pid:
                basis = "explicit project ID in repository name"
            elif project["catalog_title"] and words(repo["repository"]) == words(project["catalog_title"]):
                basis = "exact normalized title"
            else:
                continue
            bundle = cache / "readmes" / (repo["repository"] + "-supplement.json")
            if bundle.exists():
                checks.extend(json.loads(bundle.read_text()))
                continue
            owner = "Sapphirine/" + repo["repository"]
            with get(f"https://api.github.com/repos/{owner}/git/trees/HEAD?recursive=1") as response:
                if response.status_code == 409:  # Empty public repository
                    tree = []
                else:
                    response.raise_for_status()
                    tree = response.json()["tree"]
            # Inspect source material only. Code, datasets and archives are never executed.
            files = [f["path"] for f in tree if f["type"] == "blob" and f["path"].lower().endswith(".pdf")
                     and (re.search(r"report|final|slide|presentation|paper|project", f["path"], re.I)
                          or "/" not in f["path"])]
            records = []
            for name in files:
                url = "https://raw.githubusercontent.com/" + quote(owner, safe="/") + "/HEAD/" + quote(name)
                with get(url) as response:
                    data = response.content
                if not data.startswith(b"%PDF"):
                    continue
                with pymupdf.open(stream=data, filetype="pdf") as pdf:
                    text = " ".join(page.get_text() for page in pdf)
                    pages = len(pdf)
                records.append({"project_id": pid, "repository": repo["repository"], "match_basis": basis,
                                "artifact": name, "url": url, "pages": pages, "words": len(text.split()),
                                "sha256": sha256(data).hexdigest()})
            if repo["readme_url"]:
                records.append({"project_id": pid, "repository": repo["repository"], "match_basis": basis,
                                "artifact": "README.md", "url": repo["readme_url"], "pages": "",
                                "words": repo["readme_words"], "sha256": repo["readme_sha256"]})
            if not records:
                records.append({"project_id": pid, "repository": repo["repository"], "match_basis": basis,
                                "artifact": "no matching repository PDF or standard README", "url": repo["url"],
                                "pages": "", "words": 0, "sha256": ""})
            bundle.write_text(json.dumps(records))
            checks.extend(records)
    if checks:
        csv_file(output / "repository-supplements.csv", checks)

def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--catalog-html", type=Path, required=True)
    p.add_argument("--cache", type=Path, required=True)
    p.add_argument("--output", type=Path, default=FOLDER)
    args = p.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    cache = args.cache
    (cache / "readmes").mkdir(parents=True, exist_ok=True)
    index = read_index(args.catalog_html, cache)
    id_index = {norm(r["project_id"]): r["project_id"] for r in index}
    urls = {}
    for row in index:
        if row["registered_repository"]:
            urls.setdefault(row["registered_repository"].rstrip("/").lower(), []).append(row["project_id"])
    repos = []
    page = 1
    while True:
        path = cache / f"org{page}"
        if not path.exists():
            r = requests.get("https://api.github.com/users/Sapphirine/repos",
                             params={"per_page": 100, "page": page}, timeout=25)
            r.raise_for_status()
            path.write_bytes(r.content)
        current = json.loads(path.read_bytes())
        repos.extend(current)
        if len(current) < 100:
            break
        page += 1

    def review(repo):
        name, url = repo["name"], repo["html_url"]
        local = cache / "readmes" / f"{name}.json"
        matches = urls.get(url.lower(), [])
        idmatch = re.search(r"20\d{4}[-_]\d{1,3}", name)
        explicit = norm(idmatch[0].replace("_", "-")) if idmatch else None
        if local.exists():
            raw = json.loads(local.read_text())
        else:
            raw = {"readme_coverage": "standard path unavailable", "readme_url": "", "readme_words": 0, "readme_sha256": ""}
            readme = f"https://raw.githubusercontent.com/Sapphirine/{quote(name, safe='')}/{quote(repo['default_branch'], safe='/')}/README.md"
            try:
                with get(readme) as response:
                    if response.status_code == 200:
                        b = response.content
                        raw = {"readme_coverage": "read", "readme_url": readme, "readme_words": len(b.split()),
                               "readme_sha256": sha256(b).hexdigest()}
                    else:
                        raw["readme_coverage"] = f"HTTP {response.status_code} at root README.md"
            except requests.RequestException:
                raw["readme_coverage"] = "network error"
            local.write_text(json.dumps(raw))
        return {"repository": name, "url": url, "registered_catalog_ids": " | ".join(matches),
                "id_in_repository_name": explicit or "",
                "catalog_id_matching_name": id_index.get(explicit, ""), **raw}

    with ThreadPoolExecutor(4) as pool:
        rows = list(pool.map(review, repos))
    csv_file(args.output / "public-repositories.csv", rows)
    validate_repository_copies(args.output, rows, cache)
    print(f"{len(rows)} public repositories, {sum(bool(r['registered_catalog_ids']) for r in rows)} direct matches.")


if __name__ == "__main__":
    main()
