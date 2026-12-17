"""Create or verify both local artifacts for the pooling study. No publication step."""

import argparse
import csv
import hashlib
import os
from pathlib import Path
import re
import subprocess
from tempfile import TemporaryDirectory
from zipfile import ZipFile, ZipInfo, ZIP_DEFLATED

import pymupdf

ROOT = Path(__file__).resolve().parent
NAME = "weather-value-main"
PAPER = NAME + ".pdf"
TEX = "weather-value-latex.zip"
STUDY = "weather-value-research.zip"
SOURCE = [
    "manuscript/" + name
    for name in [NAME + ".tex", "build.sh", "references.bib"]
    + [
        "body/" + name + ".tex"
        for name in "abstract opening method results retail system conclusion".split()
    ]
    + ["figures/" + name + ".pdf" for name in "scale calendar replay".split()]
]
RESEARCH = (
    [
        PAPER,
        "README.md",
        "CHANGES.md",
        "package.py",
        "requirements.txt",
        "work/research/source-ledger.csv",
        "work/research/claim-evidence-matrix.csv",
        "work/research/search.md",
        "analysis/reproduce.sh",
    ]
    + SOURCE
    + [
        "analysis/" + name + ".py"
        for name in (
            "aggregation calendar_check controls coverage crossed figures "
            "intervals prices raw_check rounding tables transfer verify"
        ).split()
    ]
    + [
        "analysis/results/" + name + ".csv"
        for name in (
            "calendar calendar_tests cancellation contrasts controls correlations coverage "
            "crossed crossed_contrasts crossed_daily daily fees groups influence issued levels "
            "losalamos model_comparison price_curve raw_meters replay_gaps retail retail_contrasts "
            "retail_weather rounded_orders rounded_summary scales spikes stress support timing timings"
        ).split()
    ]
    + [
        "analysis/results/hourly_" + name + ".parquet"
        for name in ("2020_fixed", "2021_fixed", "2022_fixed", "2022_selected")
    ]
    + [
        "analysis/results/stream/" + name
        for name in (
            "provenance.ttl.gz lineage.csv posting_versions.csv revision_summary.csv hourly.nt.gz "
            "evidence.json monthly.csv revisions.nt.gz fault_trace.csv graph_summary.csv "
            "customer_versions.parquet postings.csv"
        ).split()
    ]
)


def require(value, note):
    if not value:
        raise ValueError(note)


def digest(root):
    return "".join(
        f"{hashlib.sha256((root / name).read_bytes()).hexdigest()}  {name}\n"
        for name in (PAPER, "CHANGES.md", TEX, STUDY)
    )


def bundle(root, name, entries, prefix="", write=False):
    expected = {prefix + f: (root / f) for f in sorted(entries)}
    require(len(expected) == len(entries), "Duplicate archive name")
    if write:
        with ZipFile(root / name, "w", ZIP_DEFLATED) as out:
            for entry, path in expected.items():
                info = ZipInfo(entry, (2026, 12, 16, 0, 0, 0))
                info.create_system = 3
                info.external_attr = (
                    0o100755 if path.suffix == ".sh" else 0o100644
                ) << 16
                out.writestr(
                    info, path.read_bytes(), compress_type=ZIP_DEFLATED, compresslevel=8
                )
    with ZipFile(root / name) as archive:
        require(archive.namelist() == list(expected), f"Incorrect file set in {name}")
        for entry, path in expected.items():
            require(
                archive.read(entry) == path.read_bytes(), f"Different bytes in {entry}"
            )


def publication(path):
    with pymupdf.open(path) as pdf:
        text = "\n".join(p.get_text() for p in pdf)
        require(len(pdf) == 9 and "??" not in text, "Paper length or missing reference")
        require(
            all(a in text for a in ("Calvin Chou", "Grace Yao", "Rayna Liu")),
            "Missing author",
        )
        require(
            "[25]" in text and "0.334" in text and "0.125" in text, "Incomplete paper"
        )
        require(
            all(p.rect == pymupdf.Rect(0, 0, 612, 792) for p in pdf),
            "Expected US Letter pages",
        )
        for page in pdf:
            for b in page.get_text("blocks"):
                require(
                    pymupdf.Rect(25, 23, 587, 765).contains(b[:4]),
                    f"Margin on page {page.number + 1}",
                )
    refs = re.findall(
        r"@\w+\{([^,]+),", (ROOT / "manuscript/references.bib").read_text()
    )
    with (ROOT / "work/research/source-ledger.csv").open(encoding="utf-8") as stream:
        ledger = list(csv.DictReader(stream))
    require(
        len(refs) == len(ledger) == 25 and set(refs) == {r["bib_key"] for r in ledger},
        "Source ledger and BibTeX keys differ",
    )
    return text


def rebuild(root):
    engine_path = os.pathsep.join(
        [str(ROOT.parent / ".local-tools/bin"), os.environ["PATH"]]
    )
    with TemporaryDirectory() as copy:
        with ZipFile(root / TEX) as archive:
            archive.extractall(copy)
        subprocess.run(
            ["bash", "manuscript/build.sh"],
            cwd=copy,
            check=True,
            env=dict(os.environ, PATH=engine_path),
        )
        with (
            pymupdf.open(Path(copy) / "manuscript" / PAPER) as a,
            pymupdf.open(root / PAPER) as b,
        ):
            require(len(a) == len(b), "Different clean paper length")
            for i, (p, q) in enumerate(zip(a, b, strict=True), 1):
                require(
                    p.get_pixmap().samples == q.get_pixmap().samples,
                    f"Different clean page {i}",
                )


def check(root):
    publication(root / PAPER)
    bundle(root, TEX, SOURCE)
    bundle(root, STUDY, RESEARCH, "paper-rebuild/")
    require(digest(root) == (root / "SHA256SUMS").read_text(), "Invalid checksums")


def assemble():
    with TemporaryDirectory(dir=ROOT) as temp:
        folder = Path(temp)
        for f in RESEARCH:
            source = ROOT / "manuscript" / f if f == PAPER else ROOT / f
            require(
                source.resolve().is_relative_to(ROOT) and not source.is_symlink(),
                str(source),
            )
            (folder / f).parent.mkdir(parents=True, exist_ok=True)
            (folder / f).write_bytes(source.read_bytes())
        publication(folder / PAPER)
        bundle(folder, TEX, SOURCE, write=True)
        rebuild(folder)
        bundle(folder, STUDY, RESEARCH, "paper-rebuild/", write=True)
        (folder / "SHA256SUMS").write_text(digest(folder))
        check(folder)
        for name in (PAPER, TEX, STUDY, "SHA256SUMS"):
            (folder / name).replace(ROOT / name)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--check",
        action="store_true",
        help="Compare the archived artifacts without building",
    )
    if not parser.parse_args().check:
        assemble()
    check(ROOT)
    print(
        f"Checked 9 supplement pages and 25 source records. Both archives matched {len(SOURCE)} TeX and {len(RESEARCH)} study files."
    )
