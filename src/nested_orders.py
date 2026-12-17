"""Refit the scheduled purchases for the original 100, first 1,000 and all eligible homes."""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from . import forecast, order_controls
from .market_clock import OUT, ROOT

DEST = OUT / "nested"
SIZES = {
    100: ["primary100"],
    1000: ["primary100", "prior900"],
    12854: ["primary100", "prior900", "new"],
}


def rebuild(n):
    frame = order_controls.inputs()
    all_homes = pd.read_csv(ROOT / "data/citywide/cohort.csv")
    eligible = all_homes.prior_use.isin(SIZES[n])
    if not eligible.iloc[:n].all() or eligible.sum() != n:
        raise ValueError("Unexpected nesting")
    annual = pd.read_parquet(ROOT / "data/citywide/annual_hourly.parquet").set_index(
        "timestamp_utc"
    )
    pd.testing.assert_index_equal(annual.index, frame.index)
    usage = annual[[k + "_baseline_wh" for k in SIZES[n]]].sum(axis=1) / 1000
    if n == 100:
        np.testing.assert_allclose(
            usage, frame[order_controls.TARGET], atol=1e-8, rtol=0
        )
    else:
        frame[order_controls.TARGET] = usage
    if n in (100, 1000):
        prefix = "processed" if n == 100 else "scaling"
        np.testing.assert_array_equal(
            pd.read_csv(ROOT / "data" / prefix / "cohort.csv").household_id,
            all_homes.household_id[:n],
        )
    pred, _, tuning, spec = forecast.fit_target(frame, order_controls.TARGET)
    original = pred[["actual", "weather", "no_weather", "naive"]].add_suffix("_kwh")
    original["fit_history_end_utc"] = pred.fit_history_end_utc
    original[["decision_utc", "assumed_available_utc"]] = frame.loc[
        pred.index, ["decision_utc", "assumed_available_utc"]
    ]
    controls, extra = order_controls.fit(frame, original)
    # Parquet preserves these midnight instants at millisecond precision.
    controls["fit_history_end_utc"] = controls.fit_history_end_utc.dt.as_unit("ms")
    if n == 100:
        published = pd.read_parquet(OUT / "orders.parquet")
        pd.testing.assert_frame_equal(controls, published, rtol=0, atol=1e-8)
    if n == 12854:
        previous = pd.read_parquet(
            ROOT / "outputs/citywide/refitted_predictions.parquet"
        ).set_index("timestamp_utc")
        for col in ("actual", "weather", "no_weather"):
            np.testing.assert_allclose(previous[col], pred[col], rtol=0, atol=1e-7)
    old = (
        pd.DataFrame(tuning)
        .rename(columns={"inputs": "arm", "validation_mae": "mae"})
        .drop(columns="target")
    )
    old["selected"] = [
        r.family == spec["chosen_family"]
        and r.parameter == spec["frozen_parameter"][r.arm]
        for r in old.itertuples()
    ]
    old["matched"] = False
    old["train_hours"] = spec["hours"]["train"]
    old["validation_hours"] = spec["hours"]["validation"]
    keep = [
        "actual_kwh",
        "decision_utc",
        "fit_history_end_utc",
        "assumed_available_utc",
        "naive_kwh",
        "no_weather_kwh",
        "weather_kwh",
        "same_past",
        "same_issued",
    ]
    return controls[keep].reset_index(), pd.concat([old, extra], ignore_index=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--homes", nargs="+", type=int, choices=SIZES, default=list(SIZES)
    )
    parser.add_argument("--write", action="store_true")
    parser.add_argument("--output", type=Path, default=DEST)
    args = parser.parse_args()
    with threadpool_limits(limits=1):
        for n in args.homes:
            dest = args.output / str(n)
            print("Weekly forecasts", n, flush=True)
            forecasts, tuning = rebuild(n)
            if args.write:
                dest.mkdir(parents=True, exist_ok=True)
                forecasts.to_parquet(
                    dest / "orders.parquet", index=False, compression="zstd"
                )
                tuning.to_csv(dest / "tuning.csv", index=False)
            pd.testing.assert_frame_equal(
                forecasts, pd.read_parquet(dest / "orders.parquet"), atol=1e-8, rtol=0
            )
            pd.testing.assert_frame_equal(
                tuning, pd.read_csv(dest / "tuning.csv"), atol=1e-8, rtol=0
            )
            print(
                tuning[tuning.matched | tuning.selected].to_string(index=False),
                flush=True,
            )


if __name__ == "__main__":
    main()
