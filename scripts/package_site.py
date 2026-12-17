"""Create an offline website with its directly linked tables, notes and report."""

import json
from pathlib import Path
from tempfile import TemporaryDirectory
from urllib.parse import unquote, urlsplit
from zipfile import ZipFile

if __package__:
    from .check_local_links import Links
    from .release_manifest import add, check_text, entry, inventory, local_file, verify
else:
    from check_local_links import Links
    from release_manifest import add, check_text, entry, inventory, local_file, verify

ROOT = Path(__file__).resolve().parents[1]
SITE = ROOT / "dashboard"
TARGET = ROOT / "build/nyc-grid-website.zip"


def data(name):
    text = (SITE / "data" / name).read_text()
    return json.loads(text.split("=", 1)[1].rstrip(";\n"))


def linked_files():
    """Include the files read at startup and those selected dynamically in the lab."""
    for path in inventory("website-files"):
        if path.parts[0] != "dashboard":
            continue
        page = local_file(path)
        yield page
        if path.suffix != ".html":
            continue
        html = Links()
        html.feed(page.read_text())
        for raw in html.targets:
            url = urlsplit(raw)
            if not url.scheme and not url.netloc and url.path:
                yield SITE / unquote(url.path)
    yield ROOT / "deliverables/report.pdf"
    yield ROOT / "docs/reproduction.md"
    lab = data("lab.js")
    for csv in lab["study_tables"]:
        yield ROOT / "outputs" / csv
    for card in lab["cards"] + lab["release_cards"] + data("evidence-housing.js"):
        for source in card["sources"]:
            yield ROOT / source["path"]
    for study in data("housing.js"):
        yield ROOT / study["guide"]
        yield ROOT / study["scores"]
        for _, path in study.get("related", []):
            yield ROOT / path


def public_files():
    """Limit static serving and packaging to the reviewed public paths."""
    allowed = inventory("website-files")
    if any(path.parts[0].startswith(".") for path in allowed):
        raise ValueError("Hidden website path")
    return allowed


def dependencies():
    files = public_files()
    expected = {p.as_posix(): local_file(p) for p in files}
    for source in expected.values():
        check_text(source)
    required = {item.resolve().relative_to(ROOT) for item in linked_files()}
    if required != set(files):
        raise ValueError(
            f"Review the website inventory for changes: {required ^ set(files)}"
        )
    return expected


INDEX = b"""<!doctype html>
<html lang="en"><head><meta charset="utf-8"><title>NYC Grid</title>
<meta http-equiv="refresh" content="0;url=dashboard/index.html"></head>
<body><a href="dashboard/index.html">Open NYC Grid</a></body></html>"""


def main():
    inputs = dependencies()
    TARGET.parent.mkdir(exist_ok=True)
    if TARGET.is_symlink():
        raise ValueError("Refusing to replace a symlink")
    with TemporaryDirectory(dir=TARGET.parent) as staging:
        temporary = Path(staging) / TARGET.name
        with ZipFile(temporary, "w") as archive:
            archive.writestr(entry("index.html"), INDEX)
            for name, path in inputs.items():
                add(archive, path, name)
        count = verify(temporary, inputs, {"index.html": INDEX})
        temporary.replace(TARGET)
    print(
        f"Verified {count} files in {TARGET.name} ({TARGET.stat().st_size / 2**20:.1f} MiB)."
    )


if __name__ == "__main__":
    main()
