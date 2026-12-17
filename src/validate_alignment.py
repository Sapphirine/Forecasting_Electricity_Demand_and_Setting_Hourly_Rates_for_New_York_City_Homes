"""Audit source clocks, delivery intervals, temporal joins and pre-purchase availability."""

import argparse
import json

import numpy as np
import pandas as pd


if not __package__:
    from _entrypoint import direct_script_package

    __package__ = direct_script_package()

from .ingest import DATA, HOURS, TZ


def source_integral(intervals, column):
    start = pd.DatetimeIndex(intervals.timestamp_utc)
    end = pd.DatetimeIndex(intervals.interval_end_utc)
    seconds = intervals.duration_seconds.to_numpy()
    if (
        not len(start)
        or not np.isfinite(seconds).all()
        or not np.isfinite(intervals[column]).all()
        or not np.array_equal(seconds, (end - start).total_seconds())
    ):
        raise ValueError("Incorrect duration, empty source or nonfinite price/load")
    if start[0] != HOURS[0] or end[-1] != HOURS[-1] + pd.Timedelta("1h"):
        raise ValueError("Source fails to cover the full local delivery year")
    if not start[1:].equals(end[:-1]) or (seconds <= 0).any():
        raise ValueError("Gap, overlap, or nonpositive duration in the dispatch stream")
    t = (start.append(end[-1:]) - HOURS[0]).total_seconds()
    integrated = np.r_[0.0, np.cumsum(intervals[column] * seconds)]
    return pd.Series(
        np.diff(np.interp(np.arange(8761) * 3600.0, t, integrated)) / 3600, index=HOURS
    )


def check_panel(part, household, context):
    """Detect value drift even when a partition has the expected row count."""
    key = ["timestamp_utc", "household_id"]
    if part.duplicated(key).any():
        raise ValueError("Duplicate panel key")
    joined = household.join(context, on="timestamp_utc", validate="many_to_one")
    data = part.set_index(key).sort_index()
    expected = joined.set_index(key).sort_index()
    pd.testing.assert_frame_equal(
        data, expected, check_like=True, check_exact=True, obj="hourly panel"
    )


def verify_months(root, hh, ctx):
    files = sorted(root.rglob("*.parquet"))
    expected = {
        f"source=nyc_hourly/year=2018/month={month:02d}" for month in range(1, 13)
    }
    observed = {path.parent.relative_to(root).as_posix() for path in files}
    if expected != observed:
        raise ValueError("Missing or unexpected household partitions")
    by_month = hh.timestamp_utc.dt.tz_convert(TZ).dt.month
    total = 0
    for rel in sorted(expected):
        month = int(rel[-2:])
        part = pd.read_parquet(root / rel)
        meters = hh.loc[by_month == month]
        check_panel(part, meters, ctx)
        total += len(part)
    return total


def require(ok, message):
    if not ok:
        raise ValueError(message)


def main(write=False):
    processed = DATA / "processed"
    hh = pd.read_parquet(processed / "households.parquet")
    ctx = pd.read_parquet(processed / "context.parquet").set_index("timestamp_utc")
    require(ctx.index.equals(HOURS), "Missing, extra or unordered delivery hour")
    require(
        not hh.duplicated(["timestamp_utc", "household_id"]).any(),
        "Duplicate meter interval",
    )
    require(
        not hh.isna().any(axis=None) and not ctx.isna().any(axis=None),
        "Missing meter or market input",
    )
    require(
        hh.household_id.nunique() == 100
        and hh.timestamp_utc.isin(HOURS).all()
        and hh.groupby("household_id").size().eq(len(HOURS)).all(),
        "Incomplete household roster",
    )
    panel_count = verify_months(processed / "panel", hh, ctx)
    require(panel_count == len(hh), "Panel count mismatch")
    local = ctx.index.tz_convert(TZ)
    require(
        (ctx.local_hour == local.hour).all()
        and (ctx.utc_offset == local.strftime("%z")).all()
        and (ctx.delivery_date == local.strftime("%Y-%m-%d")).all(),
        "Incorrect civil clock or date",
    )
    require(
        (ctx.interval_end_utc == ctx.index + pd.Timedelta("1h")).all()
        and ctx.duration_minutes.eq(60).all(),
        "Unexpected meter interval",
    )
    for column in ("observed_at", "observed_at_jfk"):
        require(
            (ctx[column] <= ctx.interval_end_utc).all(),
            f"Observation from later hour in {column}",
        )
    require(
        list(ctx.loc[ctx.delivery_date.eq("2018-03-11"), "local_hour"])
        == [0, 1, *range(3, 24)],
        "Spring clock",
    )
    require(
        list(ctx.loc[ctx.delivery_date.eq("2018-11-04"), "local_hour"])
        == [0, 1, 1, *range(2, 24)],
        "Fall clock",
    )
    rt = source_integral(
        pd.read_parquet(processed / "realtime_intervals.parquet"), "rt_usd_mwh"
    )
    price_error = (rt - ctx.rt_usd_mwh).abs().max()
    if price_error > 0.005001:
        raise ValueError(
            "Dispatch integration differs from the official hourly RT price"
        )
    pal = source_integral(
        pd.read_parquet(processed / "pal_intervals.parquet"), "zone_load_mw"
    )
    load_alignment = {
        str(h): float((pal.shift(h) - ctx.zone_load_mw).abs().mean())
        for h in [-1, 0, 1]
    }
    require(
        load_alignment["0"] < min(load_alignment["1"], load_alignment["-1"]),
        "PAL hour alignment",
    )
    result = {
        "verified_joined_household_hours": panel_count,
        "unique_delivery_hours": len(ctx),
        "dispatch_integral_max_abs_difference_usd_mwh": float(price_error),
        "pal_left_hold_mae_by_lag_hours_mw": load_alignment,
        "weather_timing": {},
    }
    for path in ["day_ahead.parquet", "day_ahead_jfk.parquet"]:
        wx = pd.read_parquet(DATA / "weather" / path).set_index("timestamp_utc")
        if not wx.index.equals(ctx.index):
            raise ValueError(f"Weather valid times mismatch in {path}")
        hours = pd.Timedelta("1h")
        require(
            ((wx.cycle_utc + 6 * hours) == wx.assumed_available_utc).all(),
            "MOS publication proxy",
        )
        vintage_margin = (wx.decision_utc - wx.assumed_available_utc) / hours
        # Latest historical load or temperature feature has an elapsed two-day lag.
        latest_load_available = ctx.interval_end_utc.shift(48)
        latest_obs_available = ctx[
            "observed_at_jfk" if "jfk" in path else "observed_at"
        ].shift(48)
        lag_margin = (wx.decision_utc - latest_load_available) / hours
        require(
            (vintage_margin > 0).all() and lag_margin.dropna().min() > 0,
            "Late MOS or meter",
        )
        require(
            ((wx.decision_utc - latest_obs_available).dropna() > pd.Timedelta(0)).all(),
            "Late airport observation",
        )
        lead = (wx.index - wx.decision_utc) / hours
        result["weather_timing"][path] = {
            "horizon_from_purchase_hours": [float(lead.min()), float(lead.max())],
            "assumed_available_before_purchase_hours": [
                float(vintage_margin.min()),
                float(vintage_margin.max()),
            ],
            "latest_lagged_load_before_purchase_hours": [
                float(lag_margin.min()),
                float(lag_margin.max()),
            ],
        }
    record = processed / "alignment.json"
    if write:
        record.write_text(json.dumps(result, indent=2) + "\n")
    elif json.loads(record.read_text()) != result:
        raise ValueError("Saved clock audit differs from the inputs")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--write", action="store_true", help="Publish an updated audit after ingestion"
    )
    main(parser.parse_args().write)
