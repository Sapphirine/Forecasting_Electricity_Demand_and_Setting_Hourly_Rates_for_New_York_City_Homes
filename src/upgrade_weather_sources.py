"""Retrieve pinned GFS MOS station-years and January–October 2026 NYISO market bundles."""

import argparse
import gzip
from concurrent.futures import ThreadPoolExecutor

import pandas as pd

if not __package__:
    from _entrypoint import direct_script_package
    __package__ = direct_script_package()

from .ingest import DATA, MARKETS, NYISO, source
from .multiyear_sources import RAW as PRIOR_RAW, WEATHER_URL

INPUT = DATA / "forecast_upgrade"
RAW = DATA / "raw/forecast_upgrade"
YEARS = (2012, *range(2014, 2027))
LAST_MONTH = 10


def weather_spec(station, year):
    url = WEATHER_URL.format(previous=year - 1, end=year + 1).replace(
        "station=KLGA", f"station={station}"
    )
    if year == 2026:
        url = url.replace("year2=2027&month2=1", "year2=2026&month2=11")
    path = (
        PRIOR_RAW / f"{station}_{year}.csv"
        if station == "KLGA" and year < 2026
        else RAW / f"{station}_{year}.csv"
    )
    return url, path


def market_specs():
    for month in range(1, LAST_MONTH + 1):
        for product, (suffix, _, _) in MARKETS.items():
            name = f"2026{month:02}01{product}{suffix}_csv.zip"
            yield f"{NYISO}/{product}/{name}", RAW / "nyiso" / name


def get_weather(offline):
    rows = []
    for y in (2012, 2018, *[year for year in YEARS if year not in (2012, 2018)]):
        for station in ("KLGA", "KJFK"):
            url, path = weather_spec(station, y)
            local = DATA / "weather/kjfk_gfs_mos.csv.gz"
            if (
                y == 2018
                and station == "KJFK"
                and not path.exists()
                and local.is_file()
            ):
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_bytes(gzip.decompress(local.read_bytes()))
            rows.append(source(url, path, offline))
        print(f"Verified both airport raw files for {y}", flush=True)
    return rows


def acquire(offline):
    INPUT.mkdir(parents=True, exist_ok=True)
    with ThreadPoolExecutor(max_workers=5) as pool:
        weather = pool.submit(get_weather, offline)
        markets = list(pool.map(lambda spec: source(*spec, offline), market_specs()))
        records = weather.result() + markets
    table = pd.DataFrame(records).sort_values("path").reset_index(drop=True)
    target = INPUT / "sources.csv"
    if target.is_file():
        stable = ["path", "url", "bytes", "sha256"]
        pd.testing.assert_frame_equal(table[stable], pd.read_csv(target)[stable])
    else:
        table.to_csv(target, index=False)
    print(f"Verified {len(table)} source objects")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--offline", action="store_true")
    acquire(parser.parse_args().offline)
