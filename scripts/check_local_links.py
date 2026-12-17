"""Check the offline page graph, study anchors, release notes and evidence hashes."""

import argparse
from functools import lru_cache
import hashlib
from html import unescape
from html.parser import HTMLParser
import json
from pathlib import Path
import re
from urllib.parse import unquote, urlsplit

if __package__:
    from .build_lab import study_tables
    from .release_manifest import ROOT, inventory, local_file
else:
    from build_lab import study_tables
    from release_manifest import ROOT, inventory, local_file


class Links(HTMLParser):
    def __init__(self):
        super().__init__()
        self.targets = set()
        self.anchors = set()

    def handle_starttag(self, tag, attrs):
        for key, target in attrs:
            if key in {"href", "src", "poster"} and target:
                self.targets.add(target)
            if key == "id" or (tag == "a" and key == "name"):
                if target and target in self.anchors:
                    raise ValueError(f"Duplicate anchor {target}")
                self.anchors.add(target)


@lru_cache
def html_page(path):
    parser = Links()
    parser.feed(path.read_text(encoding="utf-8"))
    parser.close()
    return parser


def markdown_targets(text):
    """Inline destinations, reference definitions and HTML embedded in Markdown."""
    text = re.sub(r"(?ms)^ {0,3}(\x60{3,}|~{3,})[^\n]*\n.*?^ {0,3}\1[ \t]*$", "", text)
    text = re.sub(r"(\x60+)[^\n]*?\1", "code", text)
    # A link destination in angle brackets can contain spaces. Allow nested
    # parentheses in an ordinary path, plus a quoted title after the path.
    for match in re.finditer(
        r"(?m)(?:(?<!\\)\]\(\s*|^ {0,3}\[[^\]\n]+\]:[ \t]*)", text
    ):
        suffix = text[match.end() :]
        if suffix.startswith("<"):
            stop = suffix.find(">")
            if stop < 0:
                raise ValueError("Unclosed Markdown link")
            yield unescape(suffix[1:stop])
            continue
        depth = 0
        path = []
        escape = False
        for c in suffix:
            if escape:
                path.append(c)
                escape = False
                continue
            if c == "\\":
                escape = True
                continue
            if c.isspace() or (c == ")" and depth == 0):
                break
            depth += (c == "(") - (c == ")")
            path.append(c)
        if depth:
            raise ValueError(f"Unbalanced link: {''.join(path)}")
        if path:
            yield unescape("".join(path))
    for tag in re.findall(r"<(?:a|img)\s[^>]*>", text, re.I):
        parser = Links()
        parser.feed(tag)
        yield from parser.targets


@lru_cache
def headings(path):
    text = path.read_text(encoding="utf-8")
    text = re.sub(r"(?ms)^ {0,3}(\x60{3,}|~{3,})[^\n]*\n.*?^ {0,3}\1[ \t]*$", "", text)
    parser = Links()
    for tag in re.findall(r"<(?:a|section|div|span|h[1-6])\s[^>]*>", text, re.I):
        parser.feed(tag)
    parser.close()
    anchors = set(parser.anchors)
    for title in re.findall(r"(?m)^ {0,3}#{1,6}[ \t]+(.+?)[ \t]*$", text):
        title = re.sub(r"\[([^]]+)\]\([^)]+\)", r"\1", title)
        slug = re.sub(r"[^\w -]", "", unescape(title).lower()).replace(" ", "-")
        count = 0
        while (key := slug if count == 0 else f"{slug}-{count}") in anchors:
            count += 1
        anchors.add(key)
    return anchors


@lru_cache
def studies(root):
    raw = (
        (root / "dashboard/comparisons.js")
        .read_text()
        .split("const comparisonStudies = {", 1)[1]
    )
    return set(
        re.findall(r"(?m)^  ([A-Za-z][A-Za-z0-9]*):\s*\{", raw.split("\n};", 1)[0])
    )


def anchor_exists(path, fragment, root):
    if path.suffix == ".html":
        if path.name == "lab.html":
            path = path.with_name("demo.html")
        heading, divider, key = fragment.partition("/")
        if heading not in html_page(path).anchors:
            return False
        return not divider or (heading == "comparisons" and key in studies(root))
    if path.suffix == ".md":
        return fragment in headings(path)
    if path.suffix == ".pdf" and fragment.startswith("page="):
        import pymupdf

        with pymupdf.open(path) as pdf:
            return 1 <= int(fragment[5:]) <= len(pdf)
    if re.fullmatch(r"L\d+(-L?\d+)?", fragment):
        lo, *hi = [int(x) for x in re.findall(r"\d+", fragment)]
        return 1 <= lo <= (hi or [lo])[0] <= len(path.read_text().splitlines())
    return False


def resolve(raw, page, root=ROOT):
    url = urlsplit(raw)
    if url.scheme in {"https", "http", "mailto", "tel", "data"} or url.netloc:
        return None
    if url.scheme:
        raise ValueError(f"Unexpected local URI scheme {url.scheme}")
    target = (page.parent / unquote(url.path)).resolve() if url.path else page
    if not target.is_relative_to(root) or not target.exists():
        raise FileNotFoundError(f"{page.relative_to(root)} → {raw}")
    if url.fragment and not anchor_exists(target, unquote(url.fragment), root):
        raise ValueError(f"Missing section from {page.relative_to(root)} → {raw}")
    return target


def release_documents():
    entries = inventory("release-files")
    names = set(entries)
    docs = [local_file(f) for f in entries if f.suffix in (".md", ".ipynb")]
    checked = 0
    for page in docs:
        text = page.read_text(encoding="utf-8")
        if page.suffix == ".ipynb":
            text = "\n".join(
                "".join(c.get("source", []))
                for c in json.loads(text)["cells"]
                if c["cell_type"] == "markdown"
            )
        for raw in markdown_targets(text):
            target = resolve(raw, page)
            if target is None:
                continue
            member = target.relative_to(ROOT)
            if member not in names and not (
                target.is_dir() and any(f.is_relative_to(member) for f in names)
            ):
                raise FileNotFoundError(
                    f"Local destination absent from ZIP inventory: {member}"
                )
            checked += 1
    print(
        f"Verified {checked} relative links across {len(docs)} release documents and notebooks."
    )


def site_links(root=ROOT):
    count = 0
    for name in (
        "index.html",
        "datasets.html",
        "methods.html",
        "technology.html",
        "demo.html",
        "lab.html",
    ):
        page = root / "dashboard" / name
        for raw in html_page(page).targets:
            target = resolve(raw, page, root)
            if target is not None:
                if not target.is_file():
                    raise FileNotFoundError(raw)
                count += 1
    for css in (root / "dashboard").glob("*.css"):
        for raw in re.findall(r"url\(\s*['\"]?([^\s'\")]+)", css.read_text()):
            if resolve(raw, css, root) is not None:
                count += 1
    return count


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "--release-docs",
        action="store_true",
        help="Also check local Markdown links in the complete release.",
    )
    args = p.parse_args()
    if args.release_docs:
        release_documents()
    count = site_links()
    sources = 0
    lab_bundle = (
        (ROOT / "dashboard/data/lab.js")
        .read_text()
        .removeprefix("window.EXPERIMENTS=")
        .strip()
        .removesuffix(";")
    )

    def reject_nonfinite(value):
        raise ValueError(f"Invalid JSON number {value} in offline research bundle")

    tables = json.loads(lab_bundle, parse_constant=reject_nonfinite)["study_tables"]
    published = study_tables()
    if set(tables) != set(published):
        raise ValueError(
            f"Offline research tables differ from published CSVs: {set(published) ^ set(tables)}"
        )
    for name, original in published.items():
        if tables[name] != original:
            raise ValueError(f"Stale research viewer data for {name}")
    count += len(tables)
    catalogs = [
        "outputs/evidence/cards.json",
        "outputs/evidence/housing/cards.json",
        "outputs/evidence/thermal_cards.json",
    ]
    systems = "outputs/evidence/systems_cards.json"
    if (ROOT / systems).is_file():
        catalogs.append(systems)
    for card in [
        card
        for catalog in catalogs
        for card in json.loads((ROOT / catalog).read_text())
    ]:
        for source in card["sources"]:
            target = (ROOT / source["path"]).resolve()
            if not target.is_relative_to(ROOT):
                raise ValueError(f"Evidence path outside package: {target}")
            with target.open("rb") as f:
                digest = hashlib.file_digest(f, "sha256").hexdigest()
            if digest != source["sha256"]:
                raise ValueError(
                    f"Source hash mismatch for {card['id']} → {source['path']}"
                )
            sources += 1
    print(
        f"Verified {count} local dashboard links and {sources} evidence source references."
    )


if __name__ == "__main__":
    main()
