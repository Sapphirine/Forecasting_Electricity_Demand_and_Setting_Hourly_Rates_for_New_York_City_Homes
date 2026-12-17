"""Recompute neural interval coverage, hedge decisions, costs and tail risk without torch."""

if not __debug__:
    raise RuntimeError("This command needs assertion checks. Disable Python optimization.")

from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
TZ = "America/New_York"


def close(left, right):
    np.testing.assert_allclose(left, right, atol=1e-7, rtol=1e-8)


def main():
    t = ROOT / "outputs/temporal"
    h = ROOT / "outputs/hedging"
    primary = pd.read_parquet(ROOT / "outputs/forecast/predictions.parquet").set_index(
        "timestamp_utc"
    )
    p = pd.read_parquet(t / "predictions.parquet").set_index("timestamp_utc")
    pd.testing.assert_index_equal(primary.index, p.index)
    for col, source in [
        ("actual_kwh", "actual_kwh"),
        ("ridge_weather", "weather_kwh"),
        ("ridge_no_weather", "no_weather_kwh"),
    ]:
        close(p[col], primary[source])
    assert len(p) == 4417 and p.fit_history_end_utc.nunique() == 27
    assert (p.fit_history_end_utc < p.decision_utc).all()
    cols = pd.read_csv(t / "metrics.csv").set_index("model")
    all_dates = p.index.tz_convert(TZ).strftime("%Y-%m-%d")
    intervals = pd.read_parquet(t / "intervals.parquet")
    for col in cols.index:
        close((p[col] - p.actual_kwh).abs().mean(), cols.loc[col, "mae"])
        i = intervals[intervals.model == col].set_index("timestamp_utc")
        assert len(i) == 4057
        assert (i.last_calibration_end_utc <= i.decision_utc).all()
        close(
            i.actual_kwh.between(i.lower_kwh, i.upper_kwh).mean(),
            cols.loc[col, "coverage"],
        )
        width = i.upper_kwh - i.lower_kwh
        penalty = 10 * (
            (i.lower_kwh - i.actual_kwh).clip(lower=0)
            + (i.actual_kwh - i.upper_kwh).clip(lower=0)
        )
        close((width + penalty).mean(), cols.loc[col, "mean_interval_score_kwh"])
        for day, w in i.groupby(i.index.tz_convert(TZ).strftime("%Y-%m-%d")):
            d = pd.Timestamp(day)
            mask = (all_dates >= (d - pd.Timedelta(days=29)).strftime("%Y-%m-%d")) & (
                all_dates <= (d - pd.Timedelta(days=2)).strftime("%Y-%m-%d")
            )
            err = abs(p[col][mask] - p.actual_kwh[mask]).sort_values().to_numpy()
            rank = int(np.ceil((len(err) + 1) * 0.8)) - 1
            close(w.upper_kwh - w.point_kwh, err[rank])
            assert w.previous_residuals.eq(len(err)).all()
    for arm in ["weather", "no_weather"]:
        if f"temporal_{arm}_cuda" in p:
            np.testing.assert_allclose(
                p[f"temporal_{arm}_cuda"],
                p[f"temporal_{arm}_cpu"],
                atol=0.001,
                rtol=0.000001,
            )

    market = pd.read_parquet(ROOT / "data/processed/context.parquet").set_index(
        "timestamp_utc"
    )
    plans = pd.read_parquet(h / "hourly.parquet")
    summary = pd.read_csv(h / "frontier.csv").set_index(["arm", "rule"])
    for key, part in plans.groupby(["arm", "rule"]):
        part = part.set_index("timestamp_utc")
        assert len(part) == 4057 and part.date.nunique() == 169
        assert (part.last_calibration_end_utc <= part.decision_utc).all()
        assert part.purchase_kwh.between(
            0.85 * part.point_kwh - 1e-9, 1.15 * part.point_kwh + 1e-9
        ).all()
        close(part.point_kwh, primary.loc[part.index, key[0] + "_kwh"])
        close(part.realized_kwh, primary.loc[part.index, "actual_kwh"])
        da = market.da_usd_mwh.loc[part.index] / 1000
        rt = market.rt_usd_mwh.loc[part.index] / 1000
        cost = rt * part.realized_kwh + (da - rt) * part.purchase_kwh
        close(part.cost_usd, cost)
        close(summary.loc[key, "cost_usd"], cost.sum())
        ranked = cost.groupby(part.date).sum().sort_values(ascending=False).to_numpy()
        close(
            summary.loc[key, "daily_cvar95_usd"],
            (sum(ranked[:8]) + 0.45 * ranked[8]) / 8.45,
        )
        close(
            part.purchase_kwh + part.shortfall_kwh - part.surplus_kwh, part.realized_kwh
        )
        # Recreate each daypart's quantile and one-sided constraint independently.
        for day, w in part.groupby("date"):
            d = pd.Timestamp(day)
            allowed = (
                all_dates >= (d - pd.Timedelta(days=29)).strftime("%Y-%m-%d")
            ) & (all_dates <= (d - pd.Timedelta(days=2)).strftime("%Y-%m-%d"))
            residual = (primary.actual_kwh - primary[key[0] + "_kwh"])[allowed]
            quantile = {
                "q10": 0.1,
                "q25": 0.25,
                "median": 0.5,
                "q75": 0.75,
                "q90": 0.9,
            }.get(key[1])
            if quantile is None:
                close(w.purchase_kwh, w.point_kwh)
                continue
            by_band = residual.groupby(
                residual.index.tz_convert(TZ).hour // 6
            ).quantile(quantile)
            adjusted = by_band.reindex(w.index.tz_convert(TZ).hour // 6).to_numpy()
            if quantile < 0.5:
                adjusted = np.minimum(0, adjusted)
            if quantile > 0.5:
                adjusted = np.maximum(0, adjusted)
            close(
                w.purchase_kwh,
                np.clip(w.point_kwh + adjusted, 0.85 * w.point_kwh, 1.15 * w.point_kwh),
            )
    print(
        f"Verified {len(p):,} neural forecast hours, {len(intervals):,} prediction intervals and {len(plans):,} paired hedge-hour records."
    )


if __name__ == "__main__":
    main()
