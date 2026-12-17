"""Measure contemporaneous modeled cooling demand at the household portfolio's peak."""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
if not __package__:
    from _entrypoint import direct_script_package
    __package__ = direct_script_package()

from .ingest import HOURS

ROOT = Path(__file__).resolve().parents[1]
INPUT = ROOT / "data/thermal/portfolio_cooling.parquet"
OUT = ROOT / "outputs/thermal"
COL = "out.electricity.cooling.energy_consumption"


def extract():
    keys = pd.read_csv(ROOT / "data/processed/cohort.csv").household_id
    if not keys.is_unique:
        raise ValueError("Duplicated dwelling in cohort.")
    total = np.zeros(len(HOURS))
    expected = pd.date_range(HOURS[0], periods=4 * len(HOURS), freq="15min")
    for home in keys:
        path = ROOT / f"data/raw/resstock/profiles/{home}-0.parquet"
        raw = pd.read_parquet(path, columns=["timestamp", "bldg_id", COL]).reset_index()
        utc = pd.DatetimeIndex(raw.timestamp).tz_localize("Etc/GMT+5").tz_convert(
            "UTC"
        ) - pd.Timedelta(minutes=15)
        values = raw[COL].to_numpy(dtype=float)
        if (
            not utc.equals(expected)
            or not raw.bldg_id.eq(home).all()
            or not np.isfinite(values).all()
            or values.min() < 0
        ):
            raise ValueError(f"Cooling data failed validation for {home}.")
        total += values.reshape(-1, 4).sum(axis=1)
    INPUT.parent.mkdir(parents=True, exist_ok=True)
    pd.Series(total, index=HOURS, name="cooling_kwh").to_frame().to_parquet(INPUT)


def run():
    hourly = pd.read_parquet(ROOT / "outputs/policy/hourly.parquet")
    flat = (
        hourly.query("forecast=='weather' and policy=='flat' and response=='standard'")
        .set_index("timestamp_utc")
        .sort_index()
    )
    panel = (
        pd.read_parquet(ROOT / "data/processed/households.parquet")
        .groupby("timestamp_utc")
        .flexible_kwh.sum()
    )
    rows = (
        flat[["actual_kwh"]]
        .join(pd.read_parquet(INPUT), validate="one_to_one")
        .join(panel, validate="one_to_one")
    )
    if (
        rows.isna().any().any()
        or len(rows) != 4417
        or (rows.cooling_kwh + rows.flexible_kwh > rows.actual_kwh + 0.1).any()
    ):
        raise ValueError("Invalid end-use accounting.")
    ranked = rows.sort_values("actual_kwh", ascending=False)
    metrics = []
    for label, sample in [
        ("coincident_peak", ranked.iloc[:1]),
        ("top_one_percent", ranked.iloc[: int(np.ceil(0.01 * len(ranked)))]),
        ("all_hours", rows),
    ]:
        s = sample.sum()
        metrics.append(
            {
                "hours_group": label,
                "hours": len(sample),
                "mean_demand_kw": s.actual_kwh / len(sample),
                "mean_cooling_kw": s.cooling_kwh / len(sample),
                "mean_movable_appliances_kw": s.flexible_kwh / len(sample),
                "cooling_share": s.cooling_kwh / s.actual_kwh,
                "movable_appliance_share": s.flexible_kwh / s.actual_kwh,
            }
        )
    OUT.mkdir(parents=True, exist_ok=True)
    ranked.iloc[: int(np.ceil(0.01 * len(ranked)))].to_csv(OUT / "highest_hours.csv")
    table = pd.DataFrame(metrics)
    table.to_csv(OUT / "exposure.csv", index=False)
    print(table.to_string(index=False))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--from-raw", action="store_true")
    args = parser.parse_args()
    if args.from_raw:
        extract()
    run()
