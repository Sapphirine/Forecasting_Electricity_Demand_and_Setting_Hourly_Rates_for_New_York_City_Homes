"""CPU reproduction of the additional pricing controls, with no writes to the release.

Recreate the state needed by each stage in a new temporary directory. Measurements
of remote hardware and neural training already completed there remain inputs.
A check-only invocation of the other studies compares their recalculated tables
to the distributed versions. No command contacts Google Cloud.
"""

import argparse
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
from tempfile import TemporaryDirectory
from time import perf_counter

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
VAL = ROOT / "outputs/validation"


def run(module, *args):
    print("Replaying", module, *args, flush=True)
    env = dict(
        os.environ,
        CUDA_VISIBLE_DEVICES="",
        OMP_NUM_THREADS="1",
        OPENBLAS_NUM_THREADS="1",
        MKL_NUM_THREADS="1",
        PYTHONDONTWRITEBYTECODE="1",
    )
    subprocess.run(
        [sys.executable, "-m", "src." + module, *args], cwd=ROOT, env=env, check=True
    )


def compare(folder, names):
    for name in names:
        if Path(name).suffix == ".json":
            if json.loads((folder / name).read_text()) != json.loads(
                (VAL / name).read_text()
            ):
                raise ValueError(f"Different metadata for {name}")
            continue
        read = pd.read_csv if Path(name).suffix == ".csv" else pd.read_parquet
        a, b = read(folder / name), read(VAL / name)
        if Path(name).name == "citywide_12854_bilevel_summary.csv":
            if not (a.seconds > 0).all():
                raise ValueError("Invalid elapsed time")
            a, b = a.drop(columns="seconds"), b.drop(columns="seconds")
        pd.testing.assert_frame_equal(a, b, rtol=1e-11, atol=1e-7, obj=str(name))
    print("Matched", len(names), "recomputed ledgers and tables.", flush=True)


def primary(folder):
    run("market_clock", "--output", folder)
    run("order_controls", "--output", folder)
    run("retail_validation", "--output", folder)
    names = [
        "operator_hours.parquet",
        "market_hours.parquet",
        "operator_scores.csv",
        "orders.parquet",
        "order_daily.csv",
        "order_scores.csv",
        "order_tuning.csv",
        "order_intervals.csv",
        "retail_bills.parquet",
        "retail_hourly.parquet",
        "lp_parity.csv",
        "retail_daily.csv",
        "retail_monthly.csv",
        "retail_summary.csv",
        "retail_intervals.csv",
        "retail_rounding.csv",
    ]
    compare(folder, names)


def regional(folder):
    run("regional_controls", "--output", folder)
    compare(
        folder,
        [
            "regional/" + name
            for name in (
                "clocks.csv",
                "daily.csv",
                "home_daily.csv",
                "home_intervals.csv",
                "intervals.csv",
                "orders.parquet",
                "summary.csv",
            )
        ],
    )


def citywide(folder):
    sys.path.insert(0, str(ROOT))
    from src.citywide_bilevel import reference_name
    import torch

    # Both calculations run on CPU. The two builds follow slightly different
    # optimization paths, so retain and compare each hourly target separately.
    target = reference_name(torch.__version__)
    print("Torch build", torch.__version__, "checking", target, flush=True)
    run("citywide_bilevel", "--device", "cpu", "--output", folder / target)
    run(
        "citywide_bilevel",
        "--device",
        "cpu",
        "--output",
        folder / target,
        "--check",
    )
    compare(
        folder,
        [
            target + "/" + name
            for name in (
                "validation.csv",
                "citywide_bilevel_hourly.parquet",
                "citywide_12854_bilevel_summary.csv",
            )
        ],
    )


def thermal(folder):
    # Replay A100 posts and compare every CPU trajectory before changing the capacity.
    run("thermal_validation", "--mode", "both", "--device", "cpu", "--check")
    output = folder / "thermal"
    for mode in ("cooling", "upgrade12"):
        (output / mode).mkdir(parents=True)
        for name in (
            "posts.parquet",
            "hourly.parquet",
            "bills.parquet",
            "summary.csv",
            "run.json",
        ):
            shutil.copyfile(VAL / "thermal" / mode / name, output / mode / name)
    run(
        "thermal_validation",
        "--mode",
        "both",
        "--device",
        "cpu",
        "--capacity-stress",
        "--output",
        output,
    )
    compare(
        folder,
        [
            f"thermal/{mode}/{name}"
            for mode in ("cooling", "upgrade12")
            for name in ("capacity.json", "fitted_hours.parquet", "fitted_stress.csv")
        ],
    )
    run("thermal_responses")
    run("season_tests")


def nested(folder):
    # Each step compares all regenerated values to disk and raises on drift.
    run("nested_orders")
    run("nested_retail", "--refit")
    run("balanced_tariff")
    run("bid_increments")
    run("delivered_history", "--refit")
    run("rate_comparisons", "--refit")
    run("retail_outcomes")
    run("recovery_bound")
    run("tariff_recovery")
    run("credit_response")
    run("interval_sensitivity")
    run("roster_clocks", "--refit")


def measured(folder):
    run("measured_validation")
    run("weather_shapes")
    run("model_audit")


STAGES = {
    f.__name__: f for f in (primary, nested, measured, regional, citywide, thermal)
}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--stage", nargs="+", choices=STAGES, default=list(STAGES))
    args = p.parse_args()
    for name in args.stage:
        before = perf_counter()
        with TemporaryDirectory(prefix="e6893-") as folder:
            STAGES[name](Path(folder))
        print(f"Verified {name} in {perf_counter() - before:.1f} seconds.", flush=True)


if __name__ == "__main__":
    main()
