"""Rebuild full-date thermal contrasts and the 169-day order control from ledgers.

In the historical midnight study the comparison is a rebound in kW/h. The
comparison across equipment scenarios instead concerns peak relief in kW.
They have different physical meanings and different pairing units.
"""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from .hedging import expected_shortfall
from .inference import paired
from .market_clock import OUT, ROOT, TZ

OLD = ROOT / "outputs/gcp_review"
DATES = pd.date_range("2018-07-01", "2018-12-31", name="date")
UTC = pd.date_range(
    "2018-07-01", "2019-01-01", freq="h", inclusive="left", tz=TZ
).tz_convert("UTC")


def profile(path):
    wide = pd.read_parquet(path).pivot(
        index="timestamp_utc", columns="policy", values="load_kwh"
    )
    if not wide.index.equals(UTC) or not np.isfinite(wide).all(axis=None):
        raise ValueError(f"Unpaired delivery hours in {path.name}")
    return wide


def rebound(load, reference):
    """Largest excess change relative to the flat profile, outside its peak hour ±1 h.

    Compute differences in physical hours before grouping. Midnight uses the
    previous day's final hour where available. Do not join December to July.
    """
    if not load.index.equals(reference.index) or load.index.tz is None:
        raise ValueError("Mismatched hourly series")
    if not (load.index.to_series().diff().iloc[1:] == pd.Timedelta(hours=1)).all():
        raise ValueError("Nonconsecutive delivery hours")
    dates = load.index.tz_convert(TZ).tz_localize(None).normalize()
    peak = reference.groupby(dates).idxmax()
    outside = abs(load.index - pd.DatetimeIndex(peak.loc[dates])) > pd.Timedelta(
        hours=1
    )
    return (load - reference).diff().where(outside).groupby(dates).max()


def thermal():
    series = pd.DataFrame(index=DATES)
    period = UTC.tz_convert(TZ).tz_localize(None).normalize()
    for mode in ("cooling", "upgrade12"):
        old = profile(ROOT / "outputs/thermal_bilevel" / mode / "hourly.parquet")
        archive = OLD / "thermal" / mode
        midnight = profile(archive / "hourly.parquet")
        np.testing.assert_allclose(
            old.flat_deadband, midnight.flat_deadband, rtol=0, atol=1e-6
        )
        posted = pd.read_csv(archive / "daily.csv", parse_dates=["date"]).pivot(
            index="date", columns="policy", values="rebound_including_midnight_kw_h"
        )
        for label, load in [
            ("joint_ramp", old.joint_ramp),
            ("midnight", midnight.midnight),
        ]:
            actual = rebound(load, midnight.flat_deadband)
            np.testing.assert_allclose(
                actual.loc[DATES], posted.loc[DATES, label], rtol=0, atol=1e-6
            )
        series["midnight_" + mode + "_kw_h"] = posted.joint_ramp - posted.midnight
        daily = pd.read_csv(
            OLD / f"extras/{mode}_daily.csv", parse_dates=["local_day"]
        ).set_index("local_day")
        np.testing.assert_allclose(
            daily.loc[DATES].joint_ramp_peak_kw,
            old.joint_ramp.groupby(period).max(),
            atol=1e-6,
            rtol=0,
        )
        series["archived_" + mode + "_kw"] = (
            daily.flat_mpc_peak_kw - daily.joint_ramp_peak_kw
        )
        folder = OUT / "thermal" / mode
        new = profile(folder / "hourly.parquet")
        peaks = new.groupby(period).max()
        effect = peaks.flat_control - peaks.joint_ramp
        table = pd.read_csv(folder / "daily.csv", parse_dates=["date"]).set_index(
            "date"
        )
        np.testing.assert_allclose(effect, table.loc[DATES].price_kw, atol=1e-6, rtol=0)
        series["corrected_" + mode + "_kw"] = effect
        series["corrected_" + mode + "_rebound_kw_h"] = rebound(
            new.joint_ramp, new.flat_control
        )

    for version in ("archived", "corrected"):
        series[version + "_difference_kw"] = (
            series[version + "_upgrade12_kw"] - series[version + "_cooling_kw"]
        )
    if series.isna().any(axis=None):
        raise ValueError("Incomplete daily thermal comparisons")
    tests = paired(series, "equipment_and_rebound")
    rows = []
    for name, values in series.items():
        total = values.sum()
        for month in range(7, 13):
            idx = series.index.month == month
            rows.append(
                dict(
                    contrast=name,
                    month=month,
                    days=int(idx.sum()),
                    mean=values[idx].mean(),
                    contribution=values[idx].sum() / len(series),
                    omitted_mean=values[~idx].mean(),
                    full_mean=total / len(series),
                )
            )
    return {
        "thermal_daily": series.reset_index(),
        "thermal_tests": tests,
        "season": pd.DataFrame(rows),
    }


def hedges():
    """Compare point-order costs with counterfactuals on the intersection of all dates."""
    held = pd.read_parquet(ROOT / "outputs/hedging/hourly.parquet")
    if not (held.last_calibration_end_utc < held.decision_utc).all():
        raise ValueError("Late error feedback")
    ctx = pd.read_parquet(ROOT / "data/processed/context.parquet").set_index(
        "timestamp_utc"
    )
    base = pd.read_parquet(OUT / "nested/100/orders.parquet").set_index("timestamp_utc")
    expected = UTC[UTC.tz_convert(TZ) >= pd.Timestamp("2018-07-16", tz=TZ)]
    dates = expected.tz_convert(TZ).tz_localize(None).normalize()
    contrasts = {}
    summaries = []
    for (arm, rule), part in held.groupby(["arm", "rule"]):
        df = part.set_index("timestamp_utc").sort_index()
        if not df.index.equals(expected):
            raise ValueError("Expected the same hourly calendar for every order")
        forecast = base.loc[expected, arm + "_kwh"]
        delivery = base.loc[expected].actual_kwh
        np.testing.assert_allclose(forecast, df.point_kwh, rtol=0, atol=1e-8)
        np.testing.assert_allclose(delivery, df.realized_kwh, rtol=0, atol=1e-8)
        q = df.purchase_kwh
        da, rt = ctx.loc[expected].da_usd_mwh, ctx.loc[expected].rt_usd_mwh
        cost = (q * da + (delivery - q) * rt) / 1000
        benefit = (q - forecast) * (rt - da) / 1000
        np.testing.assert_allclose(df.cost_usd, cost, rtol=0, atol=1e-8)
        np.testing.assert_allclose(
            df.relative_to_point_usd, -benefit, rtol=0, atol=1e-8
        )
        if ((q - forecast).abs() > 0.15 * forecast + 1e-8).any():
            raise ValueError("Quantity cap exceeded")
        gain = benefit.groupby(dates).sum()
        if rule != "point":
            contrasts[arm + "_" + rule] = gain
        summaries.append(
            dict(
                arm=arm,
                rule=rule,
                days=len(gain),
                hours=len(expected),
                cost_usd=cost.sum(),
                saving_usd=gain.sum(),
                fee_break_even_usd_mwh=1000 * gain.sum() / abs(q - forecast).sum()
                if abs(q - forecast).sum() > 0
                else np.nan,
                adjustment_mwh=(q - forecast).sum() / 1000,
                overbook_mwh=(q - delivery).clip(lower=0).sum() / 1000,
                underbook_mwh=(delivery - q).clip(lower=0).sum() / 1000,
                tail_daily_cost_usd=expected_shortfall(cost.groupby(dates).sum()),
                tail_daily_loss_usd=expected_shortfall(-gain),
                worse_days=(gain < 0).sum(),
            )
        )
    gains = pd.DataFrame(contrasts)
    tests = paired(gains, "residual_orders")
    for label in ("mean", "lo", "hi"):
        tests[label + "_usd"] = tests[label] * len(gains)
    return {"hedges": pd.DataFrame(summaries), "hedge_tests": tests}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=OUT / "season")
    parser.add_argument("--write", action="store_true")
    opt = parser.parse_args()
    results = {**thermal(), **hedges()}
    if opt.write:
        opt.output.mkdir(parents=True, exist_ok=True)
    for name, table in results.items():
        path = opt.output / (name + ".csv")
        if opt.write:
            table.to_csv(path, index=False)
        else:
            read = pd.read_csv(path, parse_dates=["date"] if "date" in table else None)
            pd.testing.assert_frame_equal(read, table, atol=1e-8, rtol=1e-10, obj=name)
    print("Checked paired thermal effects on 184 days and all 12 orders on 169 days.")


if __name__ == "__main__":
    main()
