"""Project routine LGA and JFK METAR temperatures for strictly as-of MOS verification."""

import argparse

import pandas as pd

from .mfred_data import DATA, ROOT
from .ingest import source

DEST = DATA / "observed_temperature.parquet"
MANIFEST = DATA / "observed_temperature_sources.csv"


def compile_source(item):
    station, year, url, path, expected, offline = item
    receipt = source(url, path, offline)
    digest = receipt["sha256"]
    if expected and digest != expected:
        raise ValueError(f"Source file changed: {path.name}")
    raw = pd.read_csv(path, na_values=["M"], usecols=["station", "valid", "tmpf"])
    if not raw.station.eq(station).all():
        raise ValueError(f"Invalid airport in {path.name}")
    t = pd.to_numeric(raw.tmpf, errors="coerce")
    raw = (
        pd.DataFrame(dict(report_utc=pd.to_datetime(raw.valid, utc=True), temp_c=(t - 32) * 5 / 9))
        .dropna()
        .drop_duplicates()
    )
    assert not raw.report_utc.duplicated().any() and raw.temp_c.between(-60, 55).all()
    return raw, dict(
        station=station, year=year, url=url, source_sha256=digest, source_bytes=path.stat().st_size
    )


def build(offline=False):
    lga = pd.read_csv(ROOT / "data/forecast_upgrade/observation_sources.csv")
    old = pd.read_csv(MANIFEST).set_index(["station", "year"]) if MANIFEST.exists() else None
    work = []
    for year in range(2017, 2024):
        row = lga.loc[lga.path.str.endswith(f"_{year}.csv")].iloc[0]
        work.append(("LGA", year, row.url, ROOT / "data" / row.path, row.sha256, offline))
    # One archive query retrieves JFK for the complete experiment and warm-up.
    row = lga.loc[lga.path.str.endswith("_2018.csv")].iloc[0]
    url = (
        row.url.replace("station=LGA", "station=JFK")
        .replace("month1=12&day1=26", "month1=10&day1=1")
        .replace("year2=2019&month2=1&day2=1", "year2=2023&month2=1&day2=2")
    )
    expected = old.at[("JFK", 2017), "source_sha256"] if old is not None else None
    work.append(
        (
            "JFK",
            2017,
            url,
            ROOT / "data/raw/forecast_upgrade/JFK_observed_2017_2023.csv",
            expected,
            offline,
        )
    )
    pieces = list(map(compile_source, work))
    outputs = []
    for station in ("LGA", "JFK"):
        raw = pd.concat([part for part, row in pieces if row["station"] == station])
        raw = raw.drop_duplicates().sort_values("report_utc")
        if raw.report_utc.duplicated().any():
            raise ValueError(f"Overlapping archives disagree for {station}")
        full = raw.groupby(raw.report_utc.dt.floor("h")).last()
        # Keep only the requested experiments and their strictly prior warm-up.
        full = full.loc["2017-10-01":"2023-01-01 04:00"].add_prefix(station.lower() + "_")
        outputs.append(full)
    frame = pd.concat(outputs, axis=1).sort_index().rename_axis("timestamp_utc")
    frame.to_parquet(DEST, compression="zstd")
    pd.DataFrame([row for _, row in pieces]).to_csv(MANIFEST, index=False)
    print(f"Wrote {len(frame):,} observed hours at LGA and JFK.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--offline", action="store_true")
    build(parser.parse_args().offline)
