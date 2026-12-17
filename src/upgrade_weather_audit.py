"""Independently check the forecast/measurement timestamps and recovered hourly settlement prices."""

import argparse

import numpy as np
import pandas as pd

if not __package__:
    from _entrypoint import direct_script_package
    __package__ = direct_script_package()

from .ingest import TZ
from .upgrade_weather import CLOUD_FRACTION, INPUT, REFERENCE
from .upgrade_weather_sources import weather_spec
from .upgrade_weather_observations import observation_specs


def check_july_prices(context):
    # This implementation splits intervals that cross an hour by direct intersection.
    # It uses independent arithmetic from the cumulative integral in upgrade_weather.py.
    price = pd.read_parquet(INPUT / "july_dispatch_intervals.parquet").rt_usd_mwh
    end = price.index.as_unit("ns").asi8
    local_start = pd.Timestamp("2026-07-01", tz=TZ).tz_convert("UTC")
    hour = 3600 * 10**9
    start = np.r_[local_start.value, end[:-1]]
    first_slot = (start - local_start.value) // hour
    last_slot = (end - 1 - local_start.value) // hour
    assert ((last_slot - first_slot) <= 1).all() and np.all(end > start)
    left = np.minimum(end, local_start.value + (first_slot + 1) * hour) - start
    right = end - start - left
    secs = np.bincount(first_slot, weights=left / 1e9, minlength=744) + np.bincount(
        last_slot, weights=right / 1e9, minlength=744
    )
    np.testing.assert_allclose(secs, 3600)
    avg = np.bincount(
        first_slot, weights=price * left / hour, minlength=744
    ) + np.bincount(last_slot, weights=price * right / hour, minlength=744)
    rows = context.loc[
        (context.index >= local_start)
        & (context.index < local_start + pd.Timedelta(days=31))
    ]
    np.testing.assert_allclose(avg, rows.rt_usd_mwh, atol=0.005001, rtol=0)
    assert (
        rows.rt_price_from_dispatch.sum() == 456
        and context.rt_price_from_dispatch.sum() == 456
    )


def check_archive_day(frame, observations, date):
    # Read only physically eligible slices of both archives, never later cycles or reports.
    day = pd.Timestamp(date)
    mask = frame.index.tz_convert(TZ).date == day.date()
    delivered = frame.loc[mask]
    cutoff = (
        (day - pd.Timedelta(days=1) + pd.Timedelta(hours=4))
        .tz_localize(TZ)
        .tz_convert("UTC")
    )
    assert delivered.decision_utc.eq(cutoff).all()
    for station, cycle_name, temp, dew, cloud, wind in [
        (
            "KLGA",
            "cycle_utc",
            "forecast_temp_c",
            "forecast_dewpoint_c",
            "lga_cloud_fraction",
            "lga_wind_kt",
        ),
        (
            "KJFK",
            "jfk_cycle_utc",
            "jfk_temp_c",
            "jfk_dewpoint_c",
            "jfk_cloud_fraction",
            "jfk_wind_kt",
        ),
    ]:
        src = pd.read_csv(
            weather_spec(station, day.year)[1],
            usecols=["runtime", "ftime", "tmp", "dpt", "cld", "wsp"],
        )
        src["runtime"] = pd.to_datetime(src.runtime, utc=True)
        src = src[src.runtime <= cutoff - pd.Timedelta(hours=6)].dropna(
            subset=["tmp", "dpt"]
        )
        src["ftime"] = pd.to_datetime(src.ftime, utc=True)
        bounds = src.groupby("runtime").ftime.agg(["min", "max"])
        eligible = bounds[
            (bounds["min"] <= delivered.index[0])
            & (bounds["max"] >= delivered.index[-1])
        ]
        cycle = eligible.index.max()
        assert delivered[cycle_name].eq(cycle).all()
        knots = src.loc[src.runtime == cycle].set_index("ftime").sort_index()
        knots = knots[~knots.index.duplicated()]
        knots["cld"] = knots.cld.map(CLOUD_FRACTION)
        knots[["tmp", "dpt"]] = (knots[["tmp", "dpt"]] - 32) * 5 / 9
        evaluated = (
            knots[["tmp", "dpt", "cld", "wsp"]]
            .reindex(knots.index.union(delivered.index))
            .interpolate(method="time", limit_area="inside")
            .loc[delivered.index]
        )
        np.testing.assert_allclose(
            evaluated,
            delivered[[temp, dew, cloud, wind]],
            atol=1e-10,
            rtol=0,
            equal_nan=True,
        )

    path = next(
        path for _, path in observation_specs() if path.stem.endswith(str(day.year))
    )
    obs = pd.read_csv(path, na_values="M")
    obs["valid"] = pd.to_datetime(obs.valid, utc=True)
    # Last permissible source bin is [C−2h,C−1h); a report exactly at C−1h enters the next bin.
    obs = (
        obs[(obs.valid < cutoff - pd.Timedelta(hours=1))]
        .dropna(subset=["tmpf", "dwpf"])
        .sort_values("valid")
    )
    obs = obs.groupby(obs.valid.dt.floor("h")).last()
    stored = observations.loc[delivered.index[0]]
    assert stored.last_observation_utc == obs.valid.iloc[-1]
    for hrs, column, target in [
        (6, "tmpf", "observed_temp_6h_c"),
        (24, "tmpf", "observed_temp_24h_c"),
        (72, "tmpf", "observed_temp_72h_c"),
        (24, "dwpf", "observed_dewpoint_24h_c"),
        (24, "tmpf", "mos_temp_bias_24h_c"),
    ]:
        window = obs[obs.index >= cutoff - pd.Timedelta(hours=hrs + 1)]
        values = (window[column] - 32) * 5 / 9
        if target.startswith("mos_"):
            values = values - frame.forecast_temp_c.reindex(values.index)
        expected = values.mean() if values.count() >= np.ceil(0.75 * hrs) else np.nan
        np.testing.assert_allclose(
            stored[target], expected, rtol=0, atol=1e-10, equal_nan=True
        )


def run(from_raw):
    ref = pd.read_parquet(REFERENCE)
    frame = pd.read_parquet(INPUT / "context.parquet")
    stations = pd.read_parquet(INPUT / "airports.parquet")
    obs = pd.read_parquet(INPUT / "asof_observations.parquet")
    dev = pd.read_parquet(INPUT / "development.parquet")
    homes = pd.read_parquet(INPUT / "airports_households.parquet")
    old = ref.loc[ref.index.tz_convert(TZ).year >= 2014]
    assert frame.index.is_unique and len(frame) == 112487
    pd.testing.assert_frame_equal(frame.loc[old.index, old.columns], old)
    pd.testing.assert_frame_equal(dev, frame[frame.index.tz_convert(TZ).year <= 2021])
    pd.testing.assert_frame_equal(
        homes, stations.loc[stations.index.tz_convert(TZ).year.isin([2012, 2018])]
    )
    pd.testing.assert_frame_equal(
        stations.loc[frame.index], frame.loc[:, stations.columns]
    )
    pd.testing.assert_series_equal(obs.decision_utc, stations.decision_utc)
    assert (obs.last_observation_utc + pd.Timedelta(hours=1) <= obs.decision_utc).all()
    assert len(frame[frame.index.tz_convert(TZ).year == 2026]) == 7295
    assert (frame.index.to_series().diff().dropna() == pd.Timedelta(hours=1)).all()
    cutoffs = stations[["decision_utc", "cycle_utc", "jfk_cycle_utc"]]
    for cycle in ["cycle_utc", "jfk_cycle_utc"]:
        assert (cutoffs[cycle] + pd.Timedelta(hours=6) <= cutoffs.decision_utc).all()
    for c in ["lga_cloud_fraction", "jfk_cloud_fraction"]:
        assert stations[c].between(0, 1).all()
    for c in ["jfk_wind_kt", "lga_wind_kt"]:
        assert stations[c].ge(0).all()
    check_july_prices(frame)
    if from_raw:
        dates = [
            "2012-04-16",
            "2017-03-12",
            "2018-11-04",
            "2021-01-01",
            "2026-03-08",
            "2026-07-15",
        ]
        old_cycle = frame[
            (frame.decision_utc - frame.cycle_utc) >= pd.Timedelta(hours=12)
        ].iloc[-1]
        dates.append(old_cycle.name.tz_convert(TZ).date().isoformat())
        for date in dates:
            check_archive_day(stations, obs, date)
        print(
            f"Independently reconstructed both airports and all observed lag features from eligible archive slices on {len(dates)} dates."
        )
    print(
        "Verified 105,192 historical market and weather hours, 7,295 Jan–Oct 2026 hours, 456 recovered prices, both airports and pre-origin observations."
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--from-raw",
        action="store_true",
        help="Also independently reconstruct selected issue-time slices from downloaded raw archives.",
    )
    run(parser.parse_args().from_raw)
