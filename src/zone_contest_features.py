"""Decision-time features for the chronological Zone J model comparison."""

import numpy as np
import pandas as pd
from pandas.tseries.holiday import USFederalHolidayCalendar

if not __package__:
    from _entrypoint import direct_script_package
    __package__ = direct_script_package()

from .ingest import TZ
from .multiyear import covariates
from .forecast import weekly_naive

WEATHER_COLS = [
    "forecast_temp_c",
    "forecast_dewpoint_c",
    "jfk_temp_c",
    "jfk_dewpoint_c",
    "lga_cloud_fraction",
    "lga_wind_kt",
    "jfk_cloud_fraction",
    "jfk_wind_kt",
]


OBS_COLS = [
    "observed_temp_6h_c",
    "observed_temp_24h_c",
    "observed_temp_72h_c",
    "observed_dewpoint_24h_c",
    "mos_temp_bias_24h_c",
]


def calendar(index):
    local = index.tz_convert(TZ).tz_localize(None)
    date = local.normalize()
    holidays = USFederalHolidayCalendar().holidays(
        date.min() - pd.Timedelta(days=7), date.max() + pd.Timedelta(days=7)
    )
    # Include fixed-date holidays when the observed federal closure moves to a weekday.
    special = holidays.union(
        pd.DatetimeIndex(
            [
                pd.Timestamp(year, m, d)
                for year in np.unique(local.year)
                for m, d in ((1, 1), (7, 4), (12, 25))
            ]
        )
    )
    vacation = date.isin(special)
    shoulder = ((local.month == 12) & (local.day >= 24)) | (
        (local.month == 11)
        & (local.weekday == 4)
        & (local.day >= 23)
        & (local.day <= 29)
    )
    daytype = np.where(vacation, 6, local.weekday)
    return date, daytype, vacation, shoulder, special


def prior_at_wall_clock(series, days):
    # A repeated source hour is averaged; a missing spring hour uses an elapsed-time lag.
    local = series.index.tz_convert(TZ).tz_localize(None)
    mapped = (
        series.groupby(local)
        .mean()
        .reindex(local - pd.Timedelta(days=days))
        .set_axis(series.index)
    )
    return mapped.fillna(series.shift(24 * days))


def day_lookup(series, dates, days_back=0):
    return series.reindex(dates - pd.Timedelta(days=days_back)).to_numpy()


def prepare(context):
    idx = context.index
    if (
        idx.has_duplicates
        or not idx.is_monotonic_increasing
        or not (idx.to_series().diff().dropna() == pd.Timedelta(hours=1)).all()
    ):
        raise ValueError("Zone context must be one continuous physical-hour series")
    local = idx.tz_convert(TZ)
    dates, daytype, holiday, shoulder, holidays = calendar(idx)
    y = context.zone_load_mw
    dy = y.groupby(dates)
    daily = dy.agg(["mean", "max", "min"])
    # At 04:00 on D-1, D-2 is the most recent complete civil day.
    observed_end = context.decision_utc - pd.Timedelta(hours=2)
    if ((idx.to_series() - pd.Timedelta(hours=47)) > context.decision_utc).any():
        raise ValueError("48-hour lag unavailable at the decision time")
    one_back = observed_end - pd.Timedelta(hours=1)  # last interval starts here
    last_observation = y.reindex(pd.DatetimeIndex(one_back)).to_numpy()
    hour = local.hour.to_numpy()
    angle = 2 * np.pi * (local.dayofyear - 1) / 365.25
    history = {
        "hour": hour,
        "year_sin": np.sin(angle),
        "year_cos": np.cos(angle),
        "half_year_sin": np.sin(2 * angle),
        "half_year_cos": np.cos(2 * angle),
        "holiday": holiday,
        "shoulder": shoulder,
        "preholiday": (dates + pd.Timedelta(days=1)).isin(holidays),
        "afterholiday": (dates - pd.Timedelta(days=1)).isin(holidays),
        "early_load": last_observation,
    }
    for value in range(7):
        history[f"daytype_{value}"] = daytype == value
    for d in (2, 3, 7, 14, 21, 28):
        history[f"wall_load_{d}d"] = prior_at_wall_clock(y, d)
    for d in (2, 3, 7):
        for stat in ("mean", "max", "min"):
            history[f"day_{stat}_{d}d"] = day_lookup(daily[stat], dates, d)
    history["recent_daily_mean"] = day_lookup(
        daily["mean"].rolling(7, min_periods=3).mean(), dates, 2
    )
    history["recent_daily_peak"] = day_lookup(
        daily["max"].rolling(7, min_periods=3).mean(), dates, 2
    )
    history["weekly_changes"] = history["day_mean_2d"] - day_lookup(
        daily["mean"], dates, 9
    )
    history["clock_shift"] = np.array(
        [t.utcoffset().total_seconds() / 3600 for t in local.to_pydatetime()]
    )
    lag_avg = pd.concat(
        [history[f"wall_load_{d}d"] for d in (7, 14, 21, 28)], axis=1
    ).median(axis=1)
    history["recent_weekly_profile"] = lag_avg
    history = pd.DataFrame(history, index=idx, dtype=float)
    weather = {}
    temp = context.forecast_temp_c
    dew = context.forecast_dewpoint_c
    weather["temp"] = temp
    weather["dew"] = dew
    for knot in (-5, 3, 11, 16, 20, 24, 28):
        weather[f"temp_above_{knot}"] = (temp - knot).clip(lower=0)
    for knot in (12, 18, 22):
        weather[f"dew_above_{knot}"] = (dew - knot).clip(lower=0)
    day_temp = temp.groupby(dates).agg(["mean", "max", "min"])
    for stat in day_temp:
        weather[f"target_day_temp_{stat}"] = day_lookup(day_temp[stat], dates)
    for days in (1, 2, 3, 7):
        weather[f"past_day_temp_{days}"] = day_lookup(day_temp["mean"], dates, days)
    trailing = temp.rolling(24, min_periods=12).mean()
    weather["thermal_24h"] = trailing
    weather["thermal_72h"] = temp.rolling(72, min_periods=48).mean()
    weather["effective_cooling"] = (0.65 * temp + 0.35 * trailing - 18).clip(lower=0)
    weather["humid_cooling"] = (temp - 18).clip(lower=0) * (dew - 13).clip(lower=0) / 10
    weather["prior_cooling_2d"] = (prior_at_wall_clock(temp, 2) - 18).clip(lower=0)
    weather["prior_cooling_7d"] = (prior_at_wall_clock(temp, 7) - 18).clip(lower=0)
    weather["prior_heating_2d"] = (15 - prior_at_wall_clock(temp, 2)).clip(lower=0)
    weather["prior_heating_7d"] = (15 - prior_at_wall_clock(temp, 7)).clip(lower=0)
    weather["cooling_change_7d"] = (temp - 18).clip(lower=0) - weather[
        "prior_cooling_7d"
    ]
    weather["heating_change_7d"] = (15 - temp).clip(lower=0) - weather[
        "prior_heating_7d"
    ]
    single = history.join(pd.DataFrame(weather, index=idx))
    extra = {}
    jfk = context.jfk_temp_c
    extra["jfk_delta_c"] = jfk - temp
    extra["jfk_cooling"] = (jfk - 18).clip(lower=0)
    extra["jfk_dew"] = context.jfk_dewpoint_c
    extra["jfk_missing"] = jfk.isna().astype(float)
    for c in ("lga_cloud_fraction", "lga_wind_kt", "jfk_cloud_fraction", "jfk_wind_kt"):
        extra[c] = context[c]
    extra["day_mean_cloud"] = day_lookup(
        context.lga_cloud_fraction.groupby(dates).mean(), dates
    )
    extra["cooling_sun"] = (temp - 18).clip(lower=0) * (1 - context.lga_cloud_fraction)
    enriched = single.join(pd.DataFrame(extra, index=idx))
    at_issue = context[OBS_COLS].copy()
    at_issue["forecast_minus_recent_temp"] = temp - at_issue.observed_temp_24h_c
    at_issue["forecast_minus_three_day_temp"] = temp - at_issue.observed_temp_72h_c
    at_issue["recent_cooling"] = (at_issue.observed_temp_72h_c - 18).clip(lower=0)
    observed = enriched.join(at_issue)
    # Reproduce the incumbent training mask, which starts a fresh seven-day history after any absent target.
    existing = pd.DataFrame(
        {"actual": y, "forecast_temp_c": temp, "forecast_dewpoint_c": dew}
    ).dropna(subset=["actual"])
    groups = existing.index.to_series().diff().ne(pd.Timedelta(hours=1)).cumsum()
    blocks = [covariates(g)["weather"] for _, g in existing.groupby(groups)]
    baseline = pd.concat(blocks).reindex(idx)
    return (
        {
            "baseline": baseline,
            "history": history,
            "single": single,
            "enriched": enriched,
            "observed": observed,
        },
        lag_avg,
        weekly_naive(y),
    )
