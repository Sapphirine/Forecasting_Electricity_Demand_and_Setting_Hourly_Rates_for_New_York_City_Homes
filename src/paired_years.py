"""Refit two 2012 cohorts, score 2018 orders and replay both 250-home tariffs offline."""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from . import forecast, multiyear, order_controls, paired_sources
from .inference import block_means
from .ingest import TZ
from .market_clock import OUT
from .multiyear_sources import INPUT
from .paired_retail import retail
from .paired_sources import PROJECTION, REPLICA

RESULTS = OUT / "paired_years"
PRICES = ["da_usd_mwh", "rt_usd_mwh"]
FIRST = "first 250 homes"
OTHER = "other 250 homes"
PRIMARY = "2018 original H and W"
ISSUED = "2018 add issued weather to recent observations"


def check_clocks(frame, clocks):
    local = frame.index.tz_convert(TZ).tz_localize(None).normalize()
    day = pd.Series(local, index=frame.index)
    clock = clocks.loc[frame.index]
    expected = pd.date_range("2018-01-08", "2019-01-01", freq="h", tz=TZ, inclusive="left")
    if not frame.index.equals(expected.tz_convert("UTC")) or frame.weather_fallback.any():
        raise ValueError("Expected all 8,592 test hours with issued guidance")
    for hours, observed in ((20, clock.decision), (8, clock.post)):
        gate = (day - pd.Timedelta(hours=hours)).dt.tz_localize(TZ).dt.tz_convert("UTC")
        if not observed.eq(gate).all():
            raise ValueError("Changed New York decision time")
    if not (
        clock.decision.eq(frame.decision_utc)
        & (frame.index - pd.Timedelta(hours=47) < clock.decision)
        & (frame.cycle_utc + pd.Timedelta(hours=6) < clock.decision)
        & (clock.decision < clock.da_release)
        & (clock.da_release < clock.post)
        & (clock.post < clock.rt_release)
        & (clock.post < frame.index)
    ).all():
        raise ValueError("Unavailable weather, load history or price")


def refit(context, clocks, history, *, alphas):
    expected = pd.date_range("2012-01-01 05:00", periods=8760, freq="h", tz="UTC").append(
        pd.date_range("2018-01-01 05:00", periods=8760, freq="h", tz="UTC")
    )
    if not history.index.equals(expected) or not (history.residential_kwh >= 0).all():
        raise ValueError("Expected the two complete 365-day ResStock runs")
    pred, _, params = multiyear.run(
        "paired_homes", context.join(history, validate="one_to_one"), alphas=alphas
    )
    for arm in params.values():
        if arm["final_training_hours"] != 8592 or pd.Timestamp(
            arm["final_fit_latest_label_utc"]
        ) != expected[8759] + pd.Timedelta(hours=1):
            raise ValueError("Forecast fit must end with the last 2012 simulation label")
    check_clocks(pred, clocks)
    return pred, {arm["chosen_alpha"] for arm in params.values()}


def effects(frame):
    history = (frame.history - frame.actual).abs()
    weather = (frame.weather - frame.actual).abs()
    saving = (frame.weather - frame.history) * (frame.rt_usd_mwh - frame.da_usd_mwh) / 1000

    def cost(order):
        return (order * frame.da_usd_mwh + (frame.actual - order) * frame.rt_usd_mwh) / 1000

    np.testing.assert_allclose(saving, cost(frame.history) - cost(frame.weather), rtol=0, atol=1e-9)
    return pd.DataFrame(dict(history=history, weather=weather, saving=saving, hours=1))


def forecast_summary(cohort, frame, training, size):
    rows = effects(frame)
    day = frame.index.tz_convert(TZ).tz_localize(None).normalize()
    rounded = np.floor(frame[["history", "weather"]] / 1000 + 0.5)
    standalone = (rounded.weather - rounded.history) * (frame.rt_usd_mwh - frame.da_usd_mwh)
    monthly = []
    for month, g in rows.groupby(day.strftime("%Y-%m")):
        monthly.append(
            dict(
                study=cohort
                if size == 100
                else "2012 to 2018 " + ("original 250 homes" if cohort == FIRST else OTHER),
                month=month,
                hours=len(g),
                history_mae_kwh=g.history.mean(),
                weather_mae_kwh=g.weather.mean(),
                procurement_saving_usd=g.saving.sum(),
            )
        )
    summary = dict(
        cohort=cohort,
        models=size,
        training=training,
        test_year=2018,
        start=str(day.min().date()),
        end=str(day.max().date()),
        days=day.nunique(),
        hours=len(rows),
        history_mae_kwh=rows.history.mean(),
        weather_mae_kwh=rows.weather.mean(),
        procurement_saving_usd=rows.saving.sum(),
        delivered_mwh=frame.actual.sum() / 1000,
        months_with_lower_mae=sum(r["history_mae_kwh"] > r["weather_mae_kwh"] for r in monthly),
        months_with_lower_cost=sum(r["procurement_saving_usd"] > 0 for r in monthly),
        aug_sep_saving_usd=rows.loc[day.month.isin([8, 9]), "saving"].sum(),
    )
    intervals = []
    if size == 250:
        daily = rows.groupby(day).sum()
        for length in (7, 14, 28):
            # Use the same resampled days for paired losses, hour counts and savings.
            reduction = block_means(daily.history - daily.weather, length) / block_means(
                daily.hours, length
            )
            low, high = np.quantile(reduction, [0.025, 0.975])
            lo, hi = np.quantile(block_means(daily.saving, length), [0.025, 0.975])
            intervals.append(
                dict(
                    cohort=cohort,
                    block_days=length,
                    observed_mae_improvement=rows.history.mean() - rows.weather.mean(),
                    mae_lo_kwh=low,
                    mae_hi_kwh=high,
                    mean_daily_saving_usd=daily.saving.mean(),
                    daily_saving_lo_usd=lo,
                    daily_saving_hi_usd=hi,
                    standalone_rounded_total_saving_usd=standalone.sum(),
                    max_history_order_mw=frame.history.max() / 1000,
                    max_weather_order_mw=frame.weather.max() / 1000,
                    days=len(daily),
                    total_saving_lo_usd=lo * len(daily),
                    total_saving_hi_usd=hi * len(daily),
                )
            )
    return summary, monthly, intervals


def primary_orders():
    """Refit the four 100-home ridge arms and reconcile the saved weekly orders."""
    orders = pd.read_parquet(OUT / "orders.parquet")
    frame = order_controls.inputs()
    target = order_controls.TARGET
    controls = order_controls.features(frame)
    np.testing.assert_array_equal(orders.actual_kwh, frame.loc[orders.index, target])
    for key, design in (
        ("no_weather_kwh", forecast.features(frame, target, "no_weather")),
        ("weather_kwh", forecast.features(frame, target, "weather")),
        ("ridge_past", controls["past"]),
        ("ridge_issued", controls["issued"]),
    ):
        fit = forecast.replay_model(frame, target, "ridge", 300, design)
        pd.testing.assert_index_equal(fit.index, orders.index)
        if not fit.fit_history_end_utc.eq(orders.fit_history_end_utc).all():
            raise ValueError("Weekly fit changed its history window")
        np.testing.assert_allclose(fit.prediction, orders[key], atol=1e-8, rtol=0)
    return orders


def forecasts(context, clocks, first_history, output):
    first, selected = refit(context, clocks, first_history, alphas=multiyear.ALPHAS)
    if selected != {300.0}:
        raise ValueError("Changed 2012 penalty selection")
    published = pd.read_csv(multiyear.OUT / "metrics.csv").query("study == 'paired_homes'")
    pd.testing.assert_frame_equal(
        multiyear.metrics(first), published.reset_index(drop=True), check_dtype=False, atol=1e-8, rtol=0
    )
    second_history = pd.read_parquet(REPLICA / "hourly.parquet").set_index("timestamp_utc")
    other, _ = refit(context, clocks, second_history, alphas=tuple(selected))
    pd.testing.assert_frame_equal(first[PRICES], other[PRICES])
    if output:
        for label, records in (("first", first), ("other", other)):
            records.to_parquet(output / f"{label}_predictions.parquet", compression="zstd")

    orders = primary_orders()
    if not orders.index.equals(first.index[first.index.tz_convert(TZ).month >= 7]):
        raise ValueError("Expected primary orders from July through December 2018")
    comparisons = []
    for label, old, new in (
        (PRIMARY, "no_weather_kwh", "weather_kwh"),
        (ISSUED, "ridge_past", "ridge_issued"),
    ):
        primary = first.loc[orders.index, PRICES].assign(
            actual=orders.actual_kwh, history=orders[old], weather=orders[new]
        )
        comparisons.append(forecast_summary(label, primary, "weekly 2018 refits", 100))
    for cohort, frame in ((FIRST, first), (OTHER, other)):
        comparisons.append(forecast_summary(cohort, frame, "2012 only, ridge 300", 250))
    return first, dict(
        forecast_summary=pd.DataFrame([a for a, _, _ in comparisons]),
        monthly_scores=pd.DataFrame([r for _, b, _ in comparisons for r in b]),
        block_sensitivity=pd.DataFrame([r for _, _, c in comparisons for r in c]),
    )


def run(raw=False, fetch=False, output=None):
    if output:
        output.mkdir(parents=True, exist_ok=True)
    if not (INPUT / "context.parquet").exists():
        raise FileNotFoundError(
            "Run this refit from an extracted course archive. For the CSV checks see docs/paired-years.md."
        )
    context = pd.read_parquet(INPUT / "context.parquet")
    clocks = pd.read_parquet(OUT / "market_hours.parquet")
    first = pd.read_parquet(INPUT / "residential.parquet").set_index("timestamp_utc")
    ids, _ = paired_sources.model_ids()
    history = first.residential_kwh
    predictions, tables = forecasts(context, clocks, first, output)
    params = None
    if PROJECTION.is_file() or not (raw or fetch):
        with np.load(PROJECTION, allow_pickle=False) as saved:
            params = dict(saved)
    if raw or fetch:
        rebuilt = paired_sources.build(context, clocks, history, fetch)
        if params is not None:
            if params.keys() != rebuilt.keys():
                raise ValueError("Unexpected projected fields")
            for key in params:
                np.testing.assert_allclose(rebuilt[key], params[key], rtol=0, atol=1e-12, err_msg=key)
        params = rebuilt
        if output:
            np.savez_compressed(output / PROJECTION.name, **params)
    tables.update(retail(predictions, ids, history, params, output))
    for name, frame in tables.items():
        if output:
            frame.to_csv(output / f"{name}.csv", index=False)
        else:
            expected = pd.read_csv(RESULTS / f"{name}.csv")
            pd.testing.assert_frame_equal(frame, expected, atol=1e-8, rtol=0)
    print(tables["forecast_summary"].to_string(index=False))
    print(tables["retail_summary"].query("period == 'all'").to_string(index=False))
    print(
        f"Wrote ledgers to {output}"
        if output
        else "Verified both rosters, two tariffs and all six tables."
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output",
        type=Path,
        help="Write CSVs and hourly ledgers in a scratch folder instead of checking",
    )
    parser.add_argument("--raw", action="store_true", help="Also verify 546 original files in data/raw")
    parser.add_argument(
        "--fetch", action="store_true", help="Fetch missing files before --raw checks (about 3.4 GB)"
    )
    args = parser.parse_args()
    with threadpool_limits(1):
        run(args.raw, args.fetch, args.output)
