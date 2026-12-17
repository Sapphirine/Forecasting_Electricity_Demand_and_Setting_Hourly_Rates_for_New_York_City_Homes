"""Portable cooling inputs and cutoff-eligible estimates for the retail sensitivities."""

from hashlib import sha256
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
TZ = "America/New_York"
COOL_PATH = ROOT / "data/thermal/household_cooling.parquet"
WEATHER = ROOT / "data/weather/day_ahead.parquet"


def extract_cooling():
    """Rebuild the compact, per-dwelling cooling input from cached ResStock objects."""
    households = pd.read_csv(ROOT / "data/processed/cohort.csv").household_id
    annual = pd.read_parquet(ROOT / "data/thermal/portfolio_cooling.parquet")
    expected = pd.date_range(annual.index[0], periods=4 * len(annual), freq="15min")
    column = "out.electricity.cooling.energy_consumption"
    manifest = pd.read_csv(ROOT / "data/processed/source_manifest.csv").set_index(
        "path"
    )
    profiles = {}
    for home in households:
        path = ROOT / f"data/raw/resstock/profiles/{home}-0.parquet"
        entry = manifest.loc[str(path.relative_to(ROOT / "data"))]
        if (
            path.stat().st_size != entry.bytes
            or sha256(path.read_bytes()).hexdigest() != entry.sha256
        ):
            raise ValueError(f"Source fingerprint mismatch for {home}")
        raw = pd.read_parquet(
            path, columns=["timestamp", "bldg_id", column]
        ).reset_index()
        start = pd.DatetimeIndex(raw.timestamp).tz_localize("Etc/GMT+5").tz_convert(
            "UTC"
        ) - pd.Timedelta(minutes=15)
        if not start.equals(expected) or not raw.bldg_id.eq(home).all():
            raise ValueError(f"Incorrect clock or building ID for {home}")
        values = raw[column].to_numpy(float)
        if not np.isfinite(values).all() or (values < 0).any():
            raise ValueError(f"Invalid source cooling energy for {home}")
        profiles[int(home)] = values.reshape(-1, 4).sum(axis=1)
    panel = pd.DataFrame(profiles, index=annual.index).sort_index(axis=1)
    np.testing.assert_allclose(panel.sum(axis=1), annual.cooling_kwh, atol=1e-10)
    panel.to_parquet(COOL_PATH, compression="zstd")
    return panel


def historical_window(index, target_times, days):
    """Use complete local days only, ending at midnight before the purchase morning."""
    boundary = target_times[0].tz_convert(TZ).normalize() - pd.DateOffset(days=1)
    start = boundary - pd.DateOffset(days=days)
    return (index >= start) & (index < boundary)


def historical_prices(ctx, base, times):
    past = historical_window(ctx.index, times, 30)
    history = ctx.loc[past, "da_usd_mwh"] / 1000
    local = history.index.tz_convert(TZ)
    target = times.tz_convert(TZ)
    same_type = (local.dayofweek >= 5) == (target[0].dayofweek >= 5)
    estimates = (
        history[same_type]
        .groupby(local.hour[same_type])
        .mean()
        .loc[target.hour]
        .to_numpy()
    )
    flat = max(0.01, 1.20 * np.average(history, weights=base.loc[history.index]))
    return estimates, flat, history.index[-1] + pd.Timedelta(hours=1)


def historical_price_paths(context, times, expected):
    """Use four prior same-weekday price paths; preserve target-day physical hour count."""
    origin = times[0].tz_convert(TZ).normalize()
    civil = context.index.tz_convert(TZ)
    hours = times.tz_convert(TZ).hour
    paths = []
    for lag in (7, 14, 21, 28):
        date = (origin - pd.DateOffset(days=lag)).date()
        past = context.loc[civil.date == date, "da_usd_mwh"] / 1000
        prices = (
            past.groupby(past.index.tz_convert(TZ).hour)
            .mean()
            .reindex(hours)
            .to_numpy()
        )
        paths.append(np.where(np.isfinite(prices), prices, expected))
    return paths


def cooling_forecast(panel, weather, times):
    """Eight nearest temperature analogs at each civil hour over 120 completed days."""
    past = historical_window(panel.index, times, 120)
    hist = panel.loc[past]
    temp = weather.loc[hist.index, "forecast_temp_c"].to_numpy()
    hour = hist.index.tz_convert(TZ).hour
    target = weather.loc[times]
    if (target.assumed_available_utc > target.decision_utc).any():
        raise ValueError("Weather vintage unavailable at the purchase cutoff")
    expected = []
    for day_hour, target_temp in zip(times.tz_convert(TZ).hour, target.forecast_temp_c):
        candidates = np.flatnonzero((hour == day_hour) & np.isfinite(temp))
        if len(candidates) < 8 or not np.isfinite(target_temp):
            raise ValueError("Temperature analog inputs incomplete")
        best = candidates[
            np.argsort(abs(temp[candidates] - target_temp), kind="stable")[:8]
        ]
        expected.append(hist.iloc[best].mean(axis=0).to_numpy())
    return np.column_stack(expected)


def pre_cool(estimated, actual, rate, share, participants, room):
    """Plan early energy at posted prices, then settle useful displacement and losses.

    All household matrices have households on rows and consecutive UTC hours on columns.
    Room limits additional HVAC electrical input per receiving hour; wet appliances have
    a separate capacity. A destination can be 1 or 2 physical hours earlier on the same
    civil date. Earlier commitments cannot use subsequently realized cooling load.
    """
    planned = np.zeros_like(estimated)
    early = np.zeros_like(estimated)
    for origin in range(1, len(rate)):
        possible = range(max(0, origin - 2), origin)
        # Dollar saving per kWh avoided, including electrical losses and discomfort.
        choices = []
        for dest in possible:
            lag = origin - dest
            retain = 0.95**lag
            saving = rate[origin] - rate[dest] / retain - 0.0025 * lag
            if saving > 1e-12:
                choices.append((saving, dest, retain))
        remaining = estimated[:, origin] * share * participants
        for _, dest, retain in sorted(choices, reverse=True):
            input_room = np.maximum(0.0, room - early[:, dest])
            displaced = np.minimum(remaining, input_room * retain)
            early[:, dest] += displaced / retain
            planned[:, origin] += displaced
            remaining -= displaced
    # At delivery only actual cooling up to the assumed flexible fraction can be displaced.
    useful = np.minimum(planned, actual * share * participants[:, None])
    return early, planned, useful
