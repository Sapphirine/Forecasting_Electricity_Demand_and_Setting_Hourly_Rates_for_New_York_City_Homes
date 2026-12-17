"""Optional, immutable CPU replay checkpoints for interrupted classroom runs.

A checkpoint is a private local file tree, not an installable artifact. As with
the release, use only a trusted local directory. Validate its complete manifest,
current program and runtime before copying to a fresh working directory.
"""

import hashlib
import json
from importlib.metadata import version
import os
from pathlib import Path
import platform
import shutil
import sys
import tempfile

BOUNDARIES = {
    "forecast": "-m src.zone_contest",
    "residential": "-m src.mfred",
    "profiles": "-m src.household_neural --device cpu",
    "neural": "-m src.multizone_nyiso --device cpu",
    "markets": "-m src.tsfm_benchmark --check",
    "equipment": "-m src.physical_thermal_mpc --historical --device cpu",
    "systems": "scripts/archived_tariff.py groups --device cpu",
    "tariffs": "-m src.evidence build",
}


def fingerprint(folder):
    manifest = {}
    for file in sorted(folder.rglob("*")):
        if "__pycache__" in file.parts or file.suffix == ".pyc":
            continue
        if file.is_symlink():
            raise ValueError(f"Symlink in scratch directory: {file}")
        if file.is_file():
            with file.open("rb") as stream:
                digest = hashlib.file_digest(stream, "sha256").hexdigest()
            manifest[file.relative_to(folder).as_posix()] = digest
    return manifest


def environment():
    return dict(
        python=sys.version,
        platform=platform.platform(),
        packages={
            k: version(k)
            for k in (
                "numpy",
                "pandas",
                "scipy",
                "torch",
                "pyarrow",
                "scikit-learn",
                "onnxruntime",
                "pyspark",
            )
        },
    )


def checkpoint(parent, root, stage, seconds):
    folder = Path(tempfile.mkdtemp(prefix=f"nyc-electricity-{stage}-", dir=parent))
    copy = folder / "checkout"
    shutil.copytree(root, copy, ignore=shutil.ignore_patterns("__pycache__", "*.pyc"))
    info = dict(
        checkpoint=stage,
        environment=environment(),
        timings=seconds,
        sha256=fingerprint(copy),
    )
    # Publish the manifest last. Partial copies cannot be resumed.
    partial = folder / "resume.partial"
    partial.write_text(json.dumps(info, indent=2) + "\n")
    os.replace(partial, folder / "resume.json")
    print("CPU checkpoint ready:", folder, flush=True)
    return folder


def restore(folder, root, source, commands):
    snapshot = folder / "checkout"
    info = json.loads((folder / "resume.json").read_text())
    if info["environment"] != environment():
        raise ValueError("CPU replay environment changed")
    following = BOUNDARIES[info["checkpoint"]]
    index = [" ".join(step) for step in commands].index(following)
    if list(info["timings"]) != [" ".join(step) for step in commands[:index]]:
        raise ValueError("Replay steps differ from the recorded checkpoint")
    actual = fingerprint(snapshot)
    if info["sha256"] != actual:
        raise ValueError("CPU checkpoint checksum mismatch")
    # A different programs tree could otherwise silently mix two versions.
    for part in ("src", "scripts", "requirements"):
        files = {
            path[len(part) + 1 :]: h
            for path, h in actual.items()
            if path.startswith(part + "/")
        }
        if fingerprint(source / part) != files:
            raise ValueError(f"Current {part} tree does not match checkpoint")
    if (snapshot / "data/raw").exists():
        raise ValueError("Unexpected raw data")
    if any(root.iterdir()):
        raise ValueError("Resume requires an empty scratch directory")
    shutil.copytree(
        snapshot,
        root,
        dirs_exist_ok=True,
        ignore=shutil.ignore_patterns("__pycache__", "*.pyc"),
    )
    if fingerprint(root) != actual:
        raise ValueError("Failed to copy CPU checkpoint")
    return index, info["timings"]
