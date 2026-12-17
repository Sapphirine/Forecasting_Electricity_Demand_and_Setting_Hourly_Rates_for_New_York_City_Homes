"""Attribute realized two-settlement procurement costs to mean bias and covariance.

The spread is RT minus DA and the signed load error is delivered minus purchased
MWh. All columns here are ex-post evaluation statistics. No model trains on them.
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from src import mfred_strict
from src.weather_forecast import TZ

ROOT = Path(__file__).resolve().parents[1]
CSV = "quanto_decomposition.csv"


def load_ledger(path, availability=()):
    ledger = pd.read_parquet(path)
    if "timestamp_utc" in ledger:
        ledger = ledger.set_index("timestamp_utc")
    if not ledger.index.is_unique or not ledger.index.is_monotonic_increasing:
        raise ValueError(f"Ambiguous delivery-hour index in {path}")
    local_days = ledger.index.tz_convert(TZ).tz_localize(None).normalize()
    cutoffs = (local_days - pd.Timedelta(hours=20)).tz_localize(TZ).tz_convert("UTC")
    if not (ledger.decision_utc == cutoffs).all():
        raise ValueError(f"Unexpected purchase clock in {path}")
    for field in availability:
        if not (ledger[field] < ledger.decision_utc).all():
            raise ValueError(f"{field} was unavailable at purchase in {path}")
    return ledger


def attribute_period(ledger, portfolio, period, actual, unit_mwh, rules):
    """Compare the supplied point-buying rules on exactly the same hourly rows."""
    numeric = ledger[[actual, "da_usd_mwh", "rt_usd_mwh", *rules]]
    if not len(numeric) or not np.isfinite(numeric.to_numpy()).all():
        raise ValueError(f"Incomplete quantity or price in {portfolio} {period}")
    delivered = ledger[actual].to_numpy(dtype=np.float64) * unit_mwh
    da = ledger.da_usd_mwh.to_numpy(dtype=np.float64)
    rt = ledger.rt_usd_mwh.to_numpy(dtype=np.float64)
    spread = rt - da
    mean_spread = spread.mean()
    perfect_cost = np.dot(da, delivered)
    n = len(ledger)
    rows = {}
    for rule, reference in rules.items():
        purchase = ledger[rule].to_numpy(dtype=np.float64) * unit_mwh
        error = delivered - purchase
        bias = error.mean()
        mean_term = mean_spread * bias
        # ddof=0 is necessary for the exact finite-sample product identity.
        covariance = np.mean((spread - mean_spread) * (error - bias))
        error_cost = np.dot(spread, error)
        settlement = np.dot(da, purchase) + np.dot(rt, error)
        np.testing.assert_allclose(n * (mean_term + covariance), error_cost, atol=1e-7, rtol=1e-12)
        np.testing.assert_allclose(settlement, perfect_cost + error_cost, atol=1e-7, rtol=1e-12)
        rows[rule] = dict(
            portfolio=portfolio, period=period, rule=rule, reference=reference,
            hours=n, delivered_mwh=delivered.sum(), mae_mwh=np.abs(error).mean(),
            mean_spread_usd_per_mwh=mean_spread, mean_load_error_mwh=bias,
            mean_spread_times_bias_usd_per_hour=mean_term,
            cov_spread_load_error_usd_per_hour=covariance,
            error_cost_usd=error_cost, procurement_usd=settlement,
        )
    for row in rows.values():
        ref = rows[row["reference"]]
        row["delta_mae_mwh"] = row["mae_mwh"] - ref["mae_mwh"]
        row["delta_mean_term_usd"] = n * (
            row["mean_spread_times_bias_usd_per_hour"] - ref["mean_spread_times_bias_usd_per_hour"]
        )
        row["delta_covariance_term_usd"] = n * (
            row["cov_spread_load_error_usd_per_hour"] - ref["cov_spread_load_error_usd_per_hour"]
        )
        extra = row["error_cost_usd"] - ref["error_cost_usd"]
        row["delta_cost_usd"] = extra
        row["delta_cost_usd_per_mwh"] = extra / row["delivered_mwh"]
        np.testing.assert_allclose(
            row["delta_mean_term_usd"] + row["delta_covariance_term_usd"],
            extra, atol=1e-7, rtol=1e-12,
        )
    return list(rows.values())


@threadpool_limits.wrap(limits=2)
def decomposition(data_root=ROOT, *, strict_ledger=None):
    root = Path(data_root)
    primary = load_ledger(
        root / "outputs/forecast/predictions.parquet",
        availability=("assumed_available_utc", "fit_history_end_utc"),
    )
    prices = pd.read_parquet(
        root / "data/processed/context.parquet", columns=["timestamp_utc", "da_usd_mwh", "rt_usd_mwh"]
    ).set_index("timestamp_utc")
    primary = primary.join(prices, how="left", validate="one_to_one")
    rows = attribute_period(primary, "Primary-100", "2018_Jul_Dec", "actual_kwh", 0.001,
                            {"no_weather_kwh": "no_weather_kwh", "weather_kwh": "no_weather_kwh"})

    mfred = load_ledger(root / "outputs/mfred_refits/predictions.parquet")
    rules = {f"{schedule}_{model}": f"frozen_{model}" for model in ("history", "weather_ridge", "weather")
             for schedule in ("frozen", "refit")}
    rows.extend(attribute_period(mfred, "MFRED-390", "2022", "actual_kwh", 0.001, rules))

    if strict_ledger is None:
        strict_ledger = mfred_strict.strict_weather_predictions(root)
    pd.testing.assert_index_equal(mfred.index, strict_ledger.index)
    for field in ("actual_kwh", "da_usd_mwh", "rt_usd_mwh", "decision_utc"):
        pd.testing.assert_series_equal(mfred[field], strict_ledger[field])
    rows.extend(attribute_period(strict_ledger, "MFRED-390", "2022", "actual_kwh", 0.001, {
        mfred_strict.FROZEN: mfred_strict.FROZEN, mfred_strict.WEEKLY: mfred_strict.FROZEN,
    }))
    zone = load_ledger(
        root / "outputs/purchase_contest/predictions.parquet",
        availability=("operator_available_utc", "older_available_utc"),
    )
    test = zone.loc[zone.period == "test"]
    rules = {"incumbent": "incumbent", "local_champion": "incumbent", "combined": "incumbent"}
    periods = [("2022_2026_pooled", test), *test.groupby(test.index.tz_convert(TZ).year)]
    for period, subset in periods:
        # Archived Zone J load is hourly mean MW, equivalent to MWh for each UTC hour.
        rows.extend(attribute_period(subset, "Zone J", str(period), "zone_load_mw", 1., rules))
    result = pd.DataFrame(rows)
    result["forecast_clock"] = np.where(result.portfolio.eq("MFRED-390"),
        np.where(result.rule.str.startswith("strict_"), "strict_pre_0400", "published_inclusive_0400"),
        "archived_ledger")
    return result


def write_decomposition(out_dir, *, data_root=ROOT):
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    strict = mfred_strict.strict_weather_predictions(data_root)
    frame = decomposition(data_root, strict_ledger=strict)
    strict.to_parquet(out_dir / mfred_strict.FILE, compression="zstd")
    frame.to_csv(out_dir / CSV, index=False)


def check_decomposition(out_dir, *, data_root=ROOT):
    saved = pd.read_csv(Path(out_dir) / CSV, dtype={"period": str})
    strict = mfred_strict.strict_weather_predictions(data_root)
    issued = pd.read_parquet(Path(out_dir) / mfred_strict.FILE)
    pd.testing.assert_frame_equal(strict, issued, atol=1e-8, rtol=0)
    metadata = "validation_mae_kwh"
    if {k: v for k, v in issued.attrs.items() if k != metadata} != {
        k: v for k, v in strict.attrs.items() if k != metadata
    }:
        raise ValueError("Strict MFRED model selection or fit timestamps differ")
    pd.testing.assert_series_equal(pd.Series(issued.attrs[metadata]), pd.Series(strict.attrs[metadata]),
                                   atol=1e-8, rtol=0)
    pd.testing.assert_frame_equal(decomposition(data_root, strict_ledger=strict), saved, atol=1e-7, rtol=1e-12)

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=ROOT / "outputs/multizone_nyiso")
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    (check_decomposition if args.check else write_decomposition)(args.output)
