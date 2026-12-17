"""Offer the reviewed source, offline demo and 100-home study as a smaller ZIP.

Neither the packaged code nor its inventory can authorize additional files.
Compare against the approved full inventory and local bytes before unpacking.
"""

import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
from time import perf_counter
from zipfile import ZipFile

if __package__:
    from .release_manifest import (
        ROOT,
        add,
        check_text,
        digest,
        entry,
        inventory,
        local_file,
        verify,
    )
else:
    from release_manifest import (
        ROOT,
        add,
        check_text,
        digest,
        entry,
        inventory,
        local_file,
        verify,
    )

FOLDER = "nyc-electricity-source"
TARGET = ROOT / "deliverables" / (FOLDER + ".zip")
CHECKSUMS = "source-sha256.txt"
GUIDE = "START-HERE.md"
CODE = {".py", ".sh", ".ipynb", ".tex", ".rq", ".css", ".js", ".html"}


def inputs(root=ROOT):
    full = set(inventory("release-files", root))
    compact = set(inventory("source-files", root))
    required = set(inventory("website-files", root)) | {
        p for p in full if p.suffix.lower() in CODE
    }
    required.update(
        Path(name)
        for name in (
            "Makefile",
            GUIDE,
            "outputs/gcp_review/executed-source.zip",
            "outputs/validation/cloud/base-source.zip",
            "outputs/validation/cloud/workers.zip",
            "scripts/source-files.txt",
            "scripts/release-files.txt",
            "requirements.txt",
            "docs/source-package.md",
            "deliverables/slides.pdf",
            "deliverables/slides.pptx",
            "deliverables/project-information.txt",
            "data/primary/projection.csv",
            "data/processed/households.parquet",
            "data/forecast_upgrade/operator.parquet",
            "data/forecast_upgrade/operator_sources.csv",
            "outputs/validation/operator_history.csv",
            "outputs/validation/operator_history_days.csv",
            "outputs/validation/nested/100/effects.csv",
            "outputs/validation/nested/100/rates/incentives.csv",
            "outputs/validation/nested/100/rates/recovery_prices.csv",
        )
    )
    required.update(p for p in full if p.is_relative_to("data/raw/operator"))
    if not required <= compact <= full:
        raise ValueError(
            f"Source inventory difference: {sorted(required - compact | (compact - full))}"
        )
    if any(
        x.suffix.lower() in {".mp4", ".srt"}
        or x.name in {CHECKSUMS, TARGET.name, "project-sha256.txt"}
        for x in compact
    ):
        raise ValueError("Unexpected recording or generated checksum in source archive")
    return {p.as_posix(): local_file(p, root) for p in sorted(compact)}


def checksums(files):
    return "".join(f"{digest(files[name])}  {name}\n" for name in sorted(files)).encode(
        "utf-8"
    )


def check_directory(root):
    files = inputs(root)
    payload = checksums(files)
    if local_file(CHECKSUMS, root).read_bytes() != payload:
        raise ValueError("Changed compact study member or checksum list")
    return payload


def bundle():
    files = inputs()
    for file in files.values():
        check_text(file)
    members = {FOLDER + "/" + name: path for name, path in files.items()}
    return members, {FOLDER + "/" + CHECKSUMS: checksums(files)}


def build():
    members, extra = bundle()
    if TARGET.resolve() != TARGET:
        raise ValueError("Refusing linked archive path")
    with TemporaryDirectory(dir=TARGET.parent) as temp:
        staged = Path(temp) / TARGET.name
        with ZipFile(staged, "w", allowZip64=True) as archive:
            for name, file in members.items():
                add(archive, file, name)
            for name, content in extra.items():
                archive.writestr(entry(name), content)
        count = verify(staged, members, extra)
        staged.replace(TARGET)
    print(
        f"Matched {count:,} files in {TARGET.name} ({TARGET.stat().st_size / 2**20:.1f} MiB)."
    )


def replay():
    if not __debug__:
        raise ValueError("Enable Python assertions for source verification")
    members, extra = bundle()
    with TemporaryDirectory(prefix="nyc-source-") as tmp:
        folder = Path(tmp).resolve()
        with TARGET.open("rb") as src:
            sha = hashlib.file_digest(src, "sha256").hexdigest()
            src.seek(0)
            count = verify(src, members, extra)
            src.seek(0)
            with ZipFile(src) as archive:
                archive.extractall(folder)
        root = folder / FOLDER
        before = check_directory(root)
        print(
            f"Matched {count:,} compact files. Replaying with {sys.version.split()[0]}.",
            flush=True,
        )
        env = os.environ.copy()
        for key in (
            "MAKEFLAGS",
            "MFLAGS",
            "MAKELEVEL",
            "MAKEOVERRIDES",
            "PYTHONPATH",
            "PYTHONHOME",
            "PYTHONOPTIMIZE",
        ):
            env.pop(key, None)
        env.update(
            PYTHONNOUSERSITE="1",
            PYTHONDONTWRITEBYTECODE="1",
            CUDA_VISIBLE_DEVICES="",
            MPLCONFIGDIR=str(folder / "mpl"),
            MKL_NUM_THREADS="1",
            OPENBLAS_NUM_THREADS="1",
            OMP_NUM_THREADS="1",
        )
        start = perf_counter()
        subprocess.run(
            ["make", "PYTHON=" + sys.executable, "source-study"],
            cwd=root,
            env=env,
            check=True,
        )
        elapsed = perf_counter() - start
        if check_directory(root) != before or digest(TARGET) != sha:
            raise ValueError("Compact release changed during verification")
    result = dict(
        archive=TARGET.name,
        archive_sha256=sha,
        unchanged_members=count,
        python=sys.version.split()[0],
        target="source-study",
        seconds=round(elapsed, 3),
    )
    dest = ROOT / "build" / "source-check.json"
    if dest.resolve() != dest:
        raise ValueError("Refusing a linked receipt path")
    dest.parent.mkdir(exist_ok=True)
    with TemporaryDirectory(dir=dest.parent) as tmp:
        path = Path(tmp) / dest.name
        path.write_text(json.dumps(result, indent=2) + "\n")
        path.replace(dest)
    print(f"Verified the compact 100-home study and {count:,} unchanged files.")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    cmd = p.add_mutually_exclusive_group()
    cmd.add_argument(
        "--check",
        action="store_true",
        help="Check every supplied file in a compact checkout",
    )
    cmd.add_argument(
        "--replay",
        action="store_true",
        help="Check, extract and run the compact release in scratch",
    )
    args = p.parse_args()
    if args.check:
        check_directory(ROOT)
        print("Matched the extracted source checksum list.")
    elif args.replay:
        replay()
    else:
        build()


if __name__ == "__main__":
    main()
