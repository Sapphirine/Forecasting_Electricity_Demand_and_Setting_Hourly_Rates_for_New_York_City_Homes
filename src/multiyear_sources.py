"""Fetch and checksum the independent weather-year, market and matched ResStock sources."""

import argparse
from concurrent.futures import ThreadPoolExecutor

import pandas as pd

if not __package__:
    from _entrypoint import direct_script_package
    __package__ = direct_script_package()

from .ingest import DATA, NYISO, source

RAW = DATA / "raw" / "multiyear"
INPUT = DATA / "multiyear"
YEARS = range(2014, 2026)
WEATHER_YEARS = (2012, *YEARS)
RES_YEARS = (2012, 2018)
OEDI = (
    "https://oedi-data-lake.s3.amazonaws.com/nrel-pds-building-stock/"
    "end-use-load-profiles-for-us-building-stock/2025/resstock_amy{year}_release_1/"
)
WEATHER_URL = (
    "https://mesonet.agron.iastate.edu/cgi-bin/request/mos.py?station=KLGA&model=GFS"
    "&year1={previous}&month1=12&day1=28&hour1=0&year2={end}&month2=1&day2=1&hour2=0"
)
PRODUCTS = {"palIntegrated": "", "damlbmp": "_zone", "rtlbmp": "_zone"}


def target_sources():
    for year in RES_YEARS:
        yield (
            OEDI.format(year=year)
            + "metadata_and_annual_results/by_state/full/parquet/state=NY/NY_upgrade0.parquet",
            RAW / f"NY_metadata_{year}.parquet",
        )
    for year in WEATHER_YEARS:
        yield WEATHER_URL.format(previous=year - 1, end=year + 1), RAW / f"KLGA_{year}.csv"
    for year in YEARS:
        for month in range(1, 13):
            for product, suffix in PRODUCTS.items():
                name = f"{year}{month:02d}01{product}{suffix}_csv.zip"
                existing = DATA / "raw" / "nyiso" / name
                yield f"{NYISO}/{product}/{name}", existing if year == 2018 else RAW / "nyiso" / name


def profile_specs(ids):
    for year in RES_YEARS:
        for i in ids:
            name = f"{i}-0.parquet"
            yield (
                OEDI.format(year=year)
                + "timeseries_individual_buildings/by_state/upgrade=0/state=NY/"
                + name,
                RAW / f"profiles_{year}" / name,
            )


def acquire(specs, offline, name, workers):
    path = INPUT / name
    INPUT.mkdir(exist_ok=True)
    with ThreadPoolExecutor(workers) as pool:
        rows = list(pool.map(lambda spec: source(*spec, offline), specs))
    manifest = pd.DataFrame(rows).sort_values("path").reset_index(drop=True)
    if path.exists():
        old = pd.read_csv(path)
        pd.testing.assert_frame_equal(
            old[["path", "url", "sha256", "bytes"]], manifest[["path", "url", "sha256", "bytes"]]
        )
    else:
        manifest.to_csv(path, index=False)
    print(f"{len(rows):,} source objects checked: {path}", flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--offline", action="store_true")
    args = p.parse_args()
    sources = list(target_sources())
    acquire(
        [s for s in sources if "mesonet." not in s[0]], args.offline, "market_and_metadata_sources.csv", 5
    )
    # The archive rate-limits concurrent CGI requests. Retrieve station-years consecutively.
    acquire([s for s in sources if "mesonet." in s[0]], args.offline, "weather_sources.csv", 1)
