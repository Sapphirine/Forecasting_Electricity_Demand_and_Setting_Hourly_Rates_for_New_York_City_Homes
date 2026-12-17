"""Rebuild the November data in build/ and replay the purchases or refit locally."""

if not __debug__:
    raise RuntimeError("This command needs assertion checks. Disable Python optimization.")

import argparse
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
WORK = ROOT / "build/gcp_review/work"
PUBLISHED = ROOT / "outputs/gcp_review"
CODE = Path(__file__).resolve().parent


def run(script, *args, cwd=WORK):
    subprocess.run(
        [sys.executable, str(CODE / script), *map(str, args)],
        cwd=cwd,
        check=True,
        env={**os.environ, "PYTHONPATH": str(cwd), "PYTHONDONTWRITEBYTECODE": "1"},
    )


def stage():
    run("extend.py", cwd=ROOT)
    manifest = json.loads((ROOT / "data/gcp_review/coverage.json").read_text())
    result = json.loads((WORK / "coverage.json").read_text())
    assert result["hours"] == 721 and result["days"] == 30
    for key, expected in manifest["files"].items():
        # Parquet metadata can vary by PyArrow version. Check original bytes and
        # score every rebuilt test observation against the returned ledger below.
        assert result["files"][key]["previous_sha256"] == expected["previous_sha256"]
        assert result["files"][key]["rows"] == expected["rows"]
    shutil.copytree(
        ROOT / "src",
        WORK / "src",
        dirs_exist_ok=True,
        ignore=shutil.ignore_patterns("__pycache__"),
    )
    for name in (
        "outputs/purchase_contest/predictions.parquet",
        "data/gcp_review/vintages.parquet",
        "colab_plus/expA_chronos2_covariates.py",
    ):
        dest = WORK / name
        dest.parent.mkdir(exist_ok=True, parents=True)
        shutil.copy2(ROOT / name, dest)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--refit",
        type=Path,
        metavar="CHRONOS_MODEL",
        help="Train both model families on CUDA in build/ with pinned local Chronos-2 weights",
    )
    args = parser.parse_args()
    stage()
    if args.refit is not None:
        run("forecast.py", "--model", args.refit.resolve())
        run("purchase.py")
    else:
        orders = WORK / "results/policy"
        orders.mkdir(exist_ok=True, parents=True)
        shutil.copy2(PUBLISHED / "policy/signals.parquet", orders)
        run(
            "purchase.py",
            "--stage",
            "settle",
            "--forecasts",
            PUBLISHED / "forecasts/ledger.parquet",
        )
        for name in ("daily.csv", "summary.csv", "paired.csv", "orders.parquet"):
            read = pd.read_csv if name.endswith(".csv") else pd.read_parquet
            pd.testing.assert_frame_equal(
                read(orders / name),
                read(PUBLISHED / "policy" / name),
                atol=1e-6,
                rtol=1e-11,
            )
        print(
            "All eight order schedules and the associated settlement tables reproduced."
        )
