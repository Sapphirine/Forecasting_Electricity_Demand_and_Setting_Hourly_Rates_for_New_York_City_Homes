"""Recompute the pooling study in scratch space without changing the release."""

import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
from tempfile import TemporaryDirectory

import pandas as pd
import pymupdf

ROOT = Path(__file__).resolve().parents[1]
BASE = ROOT / "paper-rebuild"
SEEDS = {"raw_meters.csv", "timings.csv"}


def main():
    if not __debug__:
        raise RuntimeError("Replay requires unoptimized Python")
    with TemporaryDirectory(prefix="nyc-pooling-") as name:
        root = Path(name)
        output = root / BASE.name
        for folder in ["data", "outputs"]:
            (root / folder).symlink_to(ROOT / folder, target_is_directory=True)
        shutil.copytree(
            ROOT / "src", root / "src", ignore=shutil.ignore_patterns("__pycache__")
        )
        shutil.copytree(
            BASE / "analysis",
            output / "analysis",
            ignore=shutil.ignore_patterns("results", "__pycache__"),
        )
        shutil.copytree(
            BASE / "manuscript",
            output / "manuscript",
            ignore=shutil.ignore_patterns(
                "*.aux",
                "*.out",
                "*.log",
                "*.blg",
                "*.bbl",
                "weather-value-main.pdf",
                "figures",
            ),
        )
        (output / "manuscript/figures").mkdir()
        tables = output / "analysis/results"
        original = BASE / "analysis/results"
        tables.mkdir()
        for seed in SEEDS:
            shutil.copyfile(original / seed, tables / seed)
        env = dict(
            os.environ,
            PYTHON=sys.executable,
            PATH=os.pathsep.join([str(ROOT / ".local-tools/bin"), os.environ["PATH"]]),
        )
        subprocess.run(
            ["bash", str(output / "analysis/reproduce.sh")],
            cwd=root,
            env=env,
            check=True,
        )

        def inventory(folder):
            return {p.relative_to(folder) for p in folder.rglob("*") if p.is_file()}

        if inventory(original) != inventory(tables):
            raise ValueError(
                f"Study output inventory changed: {inventory(original) ^ inventory(tables)}"
            )
        checked = 0
        for rel in sorted(inventory(tables)):
            if str(rel) in SEEDS or rel.suffix not in {".csv", ".parquet"}:
                continue
            read = pd.read_csv if rel.suffix == ".csv" else pd.read_parquet
            pd.testing.assert_frame_equal(
                read(original / rel),
                read(tables / rel),
                check_exact=False,
                atol=1e-8,
                rtol=1e-9,
                obj=str(rel),
            )
            checked += 1

        def audit(path):
            return {
                k: v
                for k, v in json.loads(
                    (path / "stream/evidence.json").read_text()
                ).items()
                if k
                not in {
                    "clean_runtime_seconds",
                    "resumed_seconds",
                    "clean_events_per_second",
                    "state_database_bytes",
                }
            }

        if audit(original) != audit(tables):
            raise ValueError("A stream invariant changed")
        with (
            pymupdf.open(BASE / "weather-value-main.pdf") as expected,
            pymupdf.open(output / "manuscript/weather-value-main.pdf") as actual,
        ):
            if len(expected) != len(actual) or any(
                x.get_text().split() != y.get_text().split()
                for x, y in zip(expected, actual, strict=True)
            ):
                raise ValueError("Rebuilt paper text changed")
        print(
            f"Reproduced {checked} study tables, stream invariants and paper in scratch space. "
            "Meter acquisition receipt and archived timing medians were supplied."
        )


if __name__ == "__main__":
    main()
