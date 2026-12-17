"""Build hourly as-of two-airport weather and NYISO context, preserving all historical physical hours."""

import argparse
import json
import os
import tempfile
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd

if not __package__:
    from _entrypoint import direct_script_package
    __package__ = direct_script_package()

from .ingest import DATA, MARKETS, NYISO, TZ, source
from .multiyear_context import monthly_product
from .upgrade_weather_sources import INPUT, RAW, YEARS, market_specs, weather_spec
from .weather_forecast import cutoff_for_date

CLOUD_FRACTION = {"CL": 0, "FW": 1.5 / 8, "SC": 3.5 / 8, "BK": 6 / 8, "OV": 1}
FIELDS = ("tmp", "dpt", "cloud", "wsp")
REFERENCE = DATA / "multiyear/context.parquet"


def hours_for_year(year):
    end = "2026-11-01" if year == 2026 else f"{year + 1}-01-01"
    return pd.date_range(
        f"{year}-01-01", end, freq="h", inclusive="left", tz=TZ, name="timestamp_utc"
    ).tz_convert("UTC")


def archived_runs(path, station):
    raw = pd.read_csv(
        path,
        usecols=["model", "station", "runtime", "ftime", "tmp", "dpt", "cld", "wsp"],
    )
    if not (raw.station.eq(station) & raw.model.eq("GFS")).all():
        raise ValueError(f"Wrong weather product in {path}")
    raw["runtime"] = pd.to_datetime(raw.runtime, utc=True)
    raw["ftime"] = pd.to_datetime(raw.ftime, utc=True)
    unknown = set(raw.cld.dropna()) - set(CLOUD_FRACTION)
    if unknown:
        raise ValueError(f"Unknown cloud-cover category {unknown}")
    raw["cloud"] = raw.cld.map(CLOUD_FRACTION)
    raw = raw.drop_duplicates().sort_values(["runtime", "ftime"])
    if raw.duplicated(["runtime", "ftime"]).any() or (raw.ftime < raw.runtime).any():
        raise ValueError(f"Invalid archive run times in {path}")
    raw["time"] = raw.ftime.array.as_unit("ns").asi8
    groups = {}
    valid = raw.dropna(subset=["tmp", "dpt"])
    for run, part in valid.groupby("runtime", sort=True):
        if len(part) > 1:
            groups[run] = (
                part.time.to_numpy(),
                part[list(FIELDS)].to_numpy(dtype=float),
            )
    return groups


def airport_hours(station, year):
    path = weather_spec(station, year)[1]
    groups = archived_runs(path, station)
    available = pd.DatetimeIndex(groups)
    hours = hours_for_year(year)
    values = np.full((len(hours), len(FIELDS)), np.nan)
    cycles = np.full(len(hours), np.datetime64("NaT"), dtype="datetime64[ns]")
    cutoffs = cycles.copy()
    dates = hours.tz_convert(TZ).date
    days, starts, counts = np.unique(dates, return_counts=True, return_index=True)
    for day, start, size in zip(days, starts, counts):
        cutoff = cutoff_for_date(day)
        ends = start + size
        target = hours[start:ends].as_unit("ns").asi8
        cutoffs[start:ends] = cutoff.to_datetime64()
        last = available.searchsorted(cutoff - pd.Timedelta(hours=6), side="right")
        for run in available[max(0, last - 12) : last][::-1]:
            times, forecast = groups[run]
            if times[0] > target[0] or times[-1] < target[-1]:
                continue
            cycles[start:ends] = run.to_datetime64()
            for j, column in enumerate(forecast.T):
                present = np.isfinite(column)
                if present.any():
                    values[start:ends, j] = np.interp(
                        target,
                        times[present],
                        column[present],
                        left=np.nan,
                        right=np.nan,
                    )
            break
    prefix = "lga" if station == "KLGA" else "jfk"
    values[:, :2] = (values[:, :2] - 32) * 5 / 9
    names = (
        ["forecast_temp_c", "forecast_dewpoint_c"]
        if station == "KLGA"
        else ["jfk_temp_c", "jfk_dewpoint_c"]
    )
    frame = pd.DataFrame(
        values,
        columns=names + [prefix + "_cloud_fraction", prefix + "_wind_kt"],
        index=hours,
    )
    frame["cycle_utc" if station == "KLGA" else "jfk_cycle_utc"] = pd.to_datetime(
        cycles, utc=True
    )
    frame["decision_utc"] = pd.to_datetime(cutoffs, utc=True)
    return frame


def write_table(frame, path):
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(
        dir=path.parent, suffix=".parquet", delete=False
    ) as f:
        tmp = Path(f.name)
    try:
        frame.to_parquet(tmp, compression="zstd")
        os.replace(tmp, path)
    finally:
        tmp.unlink(missing_ok=True)


def both_stations(year):
    lga = airport_hours("KLGA", year)
    jfk = airport_hours("KJFK", year)
    pd.testing.assert_series_equal(lga.decision_utc, jfk.decision_utc)
    return lga.join(jfk.drop(columns="decision_utc"))


def build_airports(years=YEARS):
    return pd.concat([both_stations(y) for y in years]).sort_index()


def restore_july_rt(frame, offline):
    filename = "20260701realtime_zone_csv.zip"
    path = RAW / "nyiso" / filename
    record = source(f"{NYISO}/realtime/{filename}", path, offline)
    manifest = INPUT / "july_dispatch_source.csv"
    if manifest.exists():
        old = pd.read_csv(manifest).iloc[0]
        if record["sha256"] != old.sha256 or record["bytes"] != old.bytes:
            raise ValueError("July dispatch source differs from the pinned archive.")
    else:
        pd.DataFrame([record]).to_csv(manifest, index=False)
    readings = []
    with zipfile.ZipFile(path) as bundle:
        for name in sorted(bundle.namelist()):
            with bundle.open(name) as f:
                raw = pd.read_csv(f)
            zone = raw.loc[raw.PTID.eq(61761) & raw.Name.eq("N.Y.C.")]
            end = (
                pd.DatetimeIndex(pd.to_datetime(zone["Time Stamp"]))
                .tz_localize(TZ, ambiguous="raise")
                .tz_convert("UTC")
            )
            readings.append(
                pd.Series(zone["LBMP ($/MWHr)"].to_numpy(dtype=float), index=end)
            )
    intervals = pd.concat(readings).rename("rt_usd_mwh").rename_axis("interval_end_utc")
    july = frame.loc[frame.index.tz_convert(TZ).month == 7]
    boundary = july.index.append(
        pd.DatetimeIndex([july.index[-1] + pd.Timedelta(hours=1)])
    )
    if (
        intervals.index.has_duplicates
        or not intervals.index.is_monotonic_increasing
        or not np.isfinite(intervals).all()
    ):
        raise ValueError("Invalid July dispatch readings.")
    points = pd.DatetimeIndex([boundary[0]]).append(intervals.index)
    duration = points.to_series().diff().iloc[1:].dt.total_seconds().to_numpy()
    if np.min(duration) <= 0 or duration.max() > 3600 or points[-1] != boundary[-1]:
        raise ValueError("Broken or excessively long July dispatch interval.")
    seconds = (points - points[0]).total_seconds().to_numpy()
    cumulative = np.r_[0.0, np.cumsum(intervals.to_numpy() * duration)]
    integrated = (
        np.diff(
            np.interp(
                (boundary - points[0]).total_seconds().to_numpy(), seconds, cumulative
            )
        )
        / 3600.0
    )
    price = pd.Series(integrated, index=july.index)
    observed = july.rt_usd_mwh.notna()
    maxerr = (price[observed] - july.rt_usd_mwh[observed]).abs().max()
    if not np.isfinite(maxerr) or maxerr > 0.005001:
        raise ValueError(f"July overlapping hourly price disagreement: {maxerr}")
    missing = july.index[~observed]
    frame.loc[missing, "rt_usd_mwh"] = price.loc[missing].round(2)
    write_table(intervals.to_frame(), INPUT / "july_dispatch_intervals.parquet")
    audit = {
        "dispatch_product": "P-24A",
        "original_missing_hourly_prices": len(missing),
        "overlap_with_published_hourly_prices": int(observed.sum()),
        "dispatch_intervals": len(intervals),
        "longest_interval_minutes": float(duration.max() / 60),
        "maximum_overlap_difference_usd_mwh": float(maxerr),
    }
    (INPUT / "july_dispatch_recovery.json").write_text(
        json.dumps(audit, indent=2) + "\n"
    )
    frame["rt_price_from_dispatch"] = frame.index.isin(missing)
    return frame


def market_2026(offline):
    series = [monthly_product(spec) for spec in market_specs()]
    frame = pd.concat(
        [
            pd.concat([s for s in series if s.name == column]).sort_index()
            for _, _, column in MARKETS.values()
        ],
        axis=1,
    ).rename_axis("timestamp_utc")
    return restore_july_rt(frame, offline)


def verify_weather(frame, reference):
    for cycle in ("cycle_utc", "jfk_cycle_utc"):
        if ((frame[cycle] + pd.Timedelta(hours=6)) > frame.decision_utc).any():
            raise ValueError("Weather issued beyond the latest eligible cycle.")
    common = reference.index.intersection(frame.index)
    for field in ["decision_utc", "cycle_utc"]:
        pd.testing.assert_series_equal(
            frame.loc[common, field], reference.loc[common, field], check_freq=False
        )
    for field in ["forecast_temp_c", "forecast_dewpoint_c"]:
        np.testing.assert_allclose(
            frame.loc[common, field],
            reference.loc[common, field],
            equal_nan=True,
            rtol=0,
            atol=1e-12,
        )


def make_context(offline):
    ref = pd.read_parquet(REFERENCE)
    airports = build_airports()
    verify_weather(airports, ref)
    write_table(airports, INPUT / "airports.parquet")
    house_years = airports.index.tz_convert(TZ).year.isin([2012, 2018])
    write_table(airports[house_years], INPUT / "airports_households.parquet")
    past = ref.loc[
        ref.index >= "2014-01-01", [col for _, _, col in MARKETS.values()]
    ].copy()
    past["rt_price_from_dispatch"] = False
    market = pd.concat([past, market_2026(offline)]).sort_index()
    weather = airports.loc[airports.index >= "2014-01-01"]
    if not weather.index.equals(market.index):
        raise ValueError(
            "Missing NYC calendar hours in market or source weather archive."
        )
    result = weather.join(market, validate="one_to_one")
    market_cols = ["da_usd_mwh", "rt_usd_mwh", "zone_load_mw"]
    if result.loc[market_2026_start() :, market_cols].isna().any().any():
        raise ValueError("Incomplete fresh-period markets or reference load.")
    write_table(result, INPUT / "context.parquet")
    dev = result[result.index.tz_convert(TZ).year < 2022]
    write_table(dev, INPUT / "development.parquet")
    return result


def market_2026_start():
    return pd.Timestamp("2026-01-01", tz=TZ).tz_convert("UTC")


def audit():
    ref = pd.read_parquet(REFERENCE)
    result = pd.read_parquet(INPUT / "context.parquet")
    airports = pd.read_parquet(INPUT / "airports.parquet")
    verify_weather(airports, ref)
    comparison = ref.index.intersection(result.index)
    pd.testing.assert_frame_equal(
        result.loc[comparison, ref.columns], ref.loc[comparison], check_freq=False
    )
    assert result.index.is_unique and result.index.is_monotonic_increasing
    assert (result.index.to_series().diff().dropna() == pd.Timedelta(hours=1)).all()
    dclock = result.index.tz_convert(TZ)
    stats = []
    for year, frame in result.groupby(dclock.year):
        dates = frame.index.tz_convert(TZ).date
        clock_by_day = frame.groupby(dates).decision_utc.first()
        assert clock_by_day.eq(
            pd.Series(
                [cutoff_for_date(d) for d in clock_by_day.index],
                index=clock_by_day.index,
            )
        ).all()
        row = {
            "year": int(year),
            "hours": len(frame),
            "days": len(clock_by_day),
            "zone_label_missing": int(frame.zone_load_mw.isna().sum()),
        }
        for cycle, prefix in [("cycle_utc", "lga"), ("jfk_cycle_utc", "jfk")]:
            delay = frame.decision_utc - frame[cycle]
            assert delay.dropna().min() >= pd.Timedelta(hours=6)
            row[prefix + "_missing_hours"] = int(frame[cycle].isna().sum())
            row[prefix + "_older_cycle_hours"] = int(
                (delay >= pd.Timedelta(hours=12)).sum()
            )
            row[prefix + "_wind_missing"] = int(frame[prefix + "_wind_kt"].isna().sum())
            row[prefix + "_cloud_missing"] = int(
                frame[prefix + "_cloud_fraction"].isna().sum()
            )
        stats.append(row)
    stats = pd.DataFrame(stats)
    stats.to_csv(INPUT / "coverage.csv", index=False)
    print(stats.to_string(index=False))
    print(
        "Original market and forecast columns confirmed on",
        len(comparison),
        "shared UTC hours.",
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--verify", action="store_true")
    p.add_argument("--offline", action="store_true")
    args = p.parse_args()
    if not args.verify:
        make_context(args.offline)
    audit()
