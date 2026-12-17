"""Derive pre-purchase thermal history using station METARs and archived day-ahead forecast errors."""

import argparse
from urllib.parse import urlencode

import numpy as np
import pandas as pd

if not __package__:
    from _entrypoint import direct_script_package
    __package__ = direct_script_package()

from .ingest import TZ, source
from .upgrade_weather import INPUT, YEARS, hours_for_year, write_table
from .upgrade_weather_sources import RAW


def observation_specs():
    for year in YEARS:
        first = pd.Timestamp(f"{year}-01-01") - pd.Timedelta(days=6)
        end = (
            pd.Timestamp("2026-11-01")
            if year == 2026
            else pd.Timestamp(f"{year + 1}-01-01")
        )
        params = [
            ("station", "LGA"),
            ("data", "tmpf"),
            ("data", "dwpf"),
            ("year1", first.year),
            ("month1", first.month),
            ("day1", first.day),
            ("year2", end.year),
            ("month2", end.month),
            ("day2", end.day),
            ("tz", "Etc/UTC"),
            ("format", "onlycomma"),
            ("latlon", "no"),
            ("elev", "no"),
            ("missing", "M"),
            ("trace", "T"),
            ("direct", "no"),
            ("report_type", 3),
        ]
        yield (
            "https://mesonet.agron.iastate.edu/cgi-bin/request/asos.py?"
            + urlencode(params),
            RAW / f"LGA_observed_{year}.csv",
        )


def acquire_observations(offline):
    records = []
    for url, path in observation_specs():
        records.append(source(url, path, offline))
        print(path.name, flush=True)
    table = pd.DataFrame(records).sort_values("path").reset_index(drop=True)
    target = INPUT / "observation_sources.csv"
    if target.is_file():
        stable = ["path", "url", "bytes", "sha256"]
        pd.testing.assert_frame_equal(table[stable], pd.read_csv(target)[stable])
    else:
        table.to_csv(target, index=False)


def build_observations():
    forecasts = pd.read_parquet(INPUT / "airports.parquet")
    parts = []
    for year, (_, path) in zip(YEARS, observation_specs()):
        reports = pd.read_csv(path, na_values=["M"])
        assert reports.station.eq("LGA").all() and len(reports) > 1000
        for field in ["tmpf", "dwpf"]:
            reports[field] = (
                (pd.to_numeric(reports[field], errors="coerce") - 32) * 5 / 9
            )
        reports = reports.dropna(subset=["tmpf", "dwpf"])
        # Archive routine reports; exact duplicate messages do not get extra weight.
        reports["valid"] = pd.to_datetime(reports.valid, utc=True)
        reports = reports.sort_values("valid").drop_duplicates(
            ["valid", "tmpf", "dwpf"]
        )
        if reports.valid.duplicated().any():
            raise ValueError(
                f"Conflicting weather observations at a shared time in {year}"
            )
        reports = reports.set_index("valid")
        if (
            (reports.tmpf < -60)
            | (reports.tmpf > 55)
            | (reports.dwpf < -75)
            | (reports.dwpf > 40)
        ).any():
            raise ValueError(f"Implausible airport temperature in {year}")
        reports["observed_utc"] = reports.index
        hourly = reports.groupby(reports.index.floor("h")).last()
        idx = hours_for_year(year)
        day = forecasts.loc[idx, "decision_utc"]
        day_idx = pd.DatetimeIndex(day.unique(), name="decision_utc")
        start = day_idx[0] - pd.Timedelta(hours=82)
        grid = pd.date_range(start, day_idx[-1], freq="h")
        hourly = hourly.reindex(grid)
        result = pd.DataFrame(index=day_idx)
        # At cutoff C, the latest included observation hour starts at C−2h and ends by C−1h.
        # This leaves at least an additional hour for reporting and archive processing.
        for hrs in [6, 24, 72]:
            known = (
                hourly.tmpf.rolling(hrs, min_periods=int(np.ceil(0.75 * hrs)))
                .mean()
                .shift(2)
            )
            result[f"observed_temp_{hrs}h_c"] = known.reindex(day_idx)
        result["observed_dewpoint_24h_c"] = (
            hourly.dwpf.rolling(24, min_periods=18).mean().shift(2).reindex(day_idx)
        )
        bias = hourly.tmpf - forecasts.forecast_temp_c.reindex(grid)
        result["mos_temp_bias_24h_c"] = (
            bias.rolling(24, min_periods=18).mean().shift(2).reindex(day_idx)
        )
        result["last_observation_utc"] = (
            hourly.observed_utc.ffill(limit=6).shift(2).reindex(day_idx)
        )
        assert (
            result.last_observation_utc.dropna() + pd.Timedelta(hours=1)
            <= result.last_observation_utc.dropna().index
        ).all()
        parts.append(
            day.to_frame().join(result, on="decision_utc", validate="many_to_one")
        )
    output = pd.concat(parts)
    write_table(output, INPUT / "asof_observations.parquet")
    cover = (
        output.isna()
        .groupby(output.index.tz_convert(TZ).year)
        .sum()
        .rename_axis("year")
    )
    cover.to_csv(INPUT / "observation_coverage.csv")
    print(cover.to_string())


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--offline", action="store_true")
    parser.add_argument("--fetch-only", action="store_true")
    args = parser.parse_args()
    acquire_observations(args.offline)
    if not args.fetch_only:
        build_observations()
