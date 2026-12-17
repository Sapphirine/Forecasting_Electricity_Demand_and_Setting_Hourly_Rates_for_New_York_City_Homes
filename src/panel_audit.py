"""Reconstruct portfolio energy and wholesale settlement from the physical Hive partitions."""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.dataset as ds

ROOT = Path(__file__).resolve().parents[1]
PANEL = ROOT / "data/processed/panel"
OUT = ROOT / "outputs/partition_benchmark"
TZ = "America/New_York"
COLUMNS = ["timestamp_utc", "baseline_kwh", "flexible_kwh"]
VALUES = ["baseline_wh", "flexible_wh", "homes"]


def arrow_hourly(path, month=None, use_partition=True):
    """Scan projected columns with bounded memory and group finite meter quantities in Wh."""
    dataset = ds.dataset(path, format="parquet", partitioning="hive")
    partition_filter = ds.field("month") == month if month and use_partition else None
    time_filter = None
    if month:
        start = pd.Timestamp(year=2018, month=month, day=1, tz=TZ)
        end = start + pd.offsets.MonthBegin(1)
        field = ds.field("timestamp_utc")
        timestamp_type = pa.timestamp("ns", tz="UTC")
        time_filter = (
            field >= pa.scalar(start.tz_convert("UTC"), type=timestamp_type)
        ) & (field < pa.scalar(end.tz_convert("UTC"), type=timestamp_type))
    parts = []
    for fragment in dataset.get_fragments(filter=partition_filter):
        for batch in fragment.to_batches(
            columns=COLUMNS, filter=time_filter, batch_size=131072, use_threads=False
        ):
            if not batch.num_rows:
                continue
            frame = batch.to_pandas(use_threads=False)
            wh = np.rint(frame[["baseline_kwh", "flexible_kwh"]].to_numpy() * 1000)
            frame["baseline_wh"], frame["flexible_wh"] = wh.astype(np.int64).T
            frame["homes"] = 1
            parts.append(frame.groupby("timestamp_utc", sort=False)[VALUES].sum())
    return pd.concat(parts).groupby(level=0).sum().sort_index()


def reference(study):
    """Independent table produced by the original aggregation path."""
    if study == "primary100":
        d = pd.read_parquet(ROOT / "data/processed/households.parquet")
        sums = d.groupby("timestamp_utc")[["baseline_kwh", "flexible_kwh"]].sum()
        wh = (sums * 1000).round().astype("int64")
        wh.columns = VALUES[:2]
        wh["homes"] = d.groupby("timestamp_utc").household_id.nunique()
    else:
        d = pd.read_parquet(ROOT / "data/citywide/annual_hourly.parquet").set_index(
            "timestamp_utc"
        )
        wh = pd.DataFrame(
            {
                key: d.filter(regex=key + "$").sum(axis=1).astype("int64")
                for key in VALUES[:2]
            }
        )
        wh["homes"] = len(pd.read_csv(ROOT / "data/citywide/cohort.csv"))
    return wh


def settlement(hourly, study):
    predictions = pd.read_parquet(
        ROOT / "outputs/residential_contest/predictions.parquet"
    )
    predictions = (
        predictions.loc[predictions.study.eq(study)]
        .set_index("timestamp_utc")
        .sort_index()
    )
    context = pd.read_parquet(ROOT / "data/processed/context.parquet").set_index(
        "timestamp_utc"
    )
    # Settlement applies to the 4,417 evaluated hours on fixed untreated load.
    d = (
        predictions[["incumbent", "selected_kwh", "actual_kwh", "selected_model"]]
        .join(hourly, validate="one_to_one")
        .join(context[["da_usd_mwh", "rt_usd_mwh"]], validate="one_to_one")
    )
    if d.isna().any().any() or len(d) != 4417:
        raise ValueError(f"Incomplete hourly join for {study}")
    energy = d.baseline_wh / 1000
    np.testing.assert_allclose(energy, d.actual_kwh, atol=1e-6, rtol=0)
    result = pd.DataFrame(
        {
            "energy_kwh": energy,
            "eligible_kwh": d.flexible_wh / 1000,
            "household_hours": d.homes,
            "delivery_hours": 1,
        },
        index=d.index,
    )
    for arm in ["incumbent", "selected_kwh"]:
        result[arm + "_usd"] = (
            d[arm] * d.da_usd_mwh + (energy - d[arm]) * d.rt_usd_mwh
        ) / 1000
    metrics = pd.read_csv(ROOT / "outputs/residential_contest/metrics.csv")
    scores = metrics.loc[
        (metrics.study == study) & (metrics.stage == "test")
    ].set_index("model")
    np.testing.assert_allclose(
        result[["incumbent_usd", "selected_kwh_usd"]].sum(),
        scores.loc[["incumbent", d.selected_model.iloc[0]], "fixed_load_cost_usd"],
        atol=1e-6,
        rtol=1e-12,
    )
    result["saving_usd"] = result.incumbent_usd - result.selected_kwh_usd
    return (
        result.groupby(result.index.tz_convert(TZ).strftime("%Y-%m"))
        .sum()
        .rename_axis("month")
        .reset_index()
    )


def primary():
    # Select a single materialized partition on each daily-clock month, including DST transitions.
    aggregate = pd.concat(
        [arrow_hourly(PANEL, month) for month in range(1, 13)]
    ).sort_index()
    pd.testing.assert_frame_equal(aggregate, reference("primary100"), check_freq=False)
    return settlement(aggregate, "primary100")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true")
    parser.add_argument(
        "--citywide-reference",
        action="store_true",
        help="Use bundled annual citywide hourly sums to independently recompute the large-panel settlement.",
    )
    args = parser.parse_args()
    if args.citywide_reference:
        result = settlement(reference("citywide12854"), "citywide12854")
        file = OUT / "citywide_settlement.csv"
    else:
        result = primary()
        file = OUT / "primary_settlement.csv"
    if args.check:
        pd.testing.assert_frame_equal(
            pd.read_csv(file), result, check_exact=False, rtol=1e-12, atol=1e-8
        )
    else:
        OUT.mkdir(exist_ok=True, parents=True)
        result.to_csv(file, index=False)
    print(
        f"Reconstructed both 4,417-hour settlements from {file.stem.removesuffix('_settlement')} energy. "
        f"Selected purchases saved ${result.saving_usd.sum():,.2f}."
    )


if __name__ == "__main__":
    main()
