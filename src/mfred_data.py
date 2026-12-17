"""Reduce public Manhattan MFRED quarter-hour cumulative registers to screened hourly energy."""
import argparse
import hashlib
import json
from pathlib import Path
from tempfile import NamedTemporaryFile, TemporaryDirectory

import numpy as np
import pandas as pd
import requests

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data/mfred"
TZ = "America/New_York"
# SHA-256 identifies the publicly downloadable Dataverse tab-separated representation.
FILES = {
    2019: (4033129, "X9MIDJ", "776a1a718fab8bb82cc76a7b99ba761394c5583f0d577f6f1494f666dec77e76"),
    2020: (6515159, "EJ2C4F", "5639430c298270f1633687c93b44466b1c76bde214489f8f028d6f4e29b8d079"),
    2021: (6515161, "EJ2C4F", "1dc167de56ea4ace46c315acae4e54bcb0845dd24a98662cade8b01aa59f1501"),
    2022: (6959167, "C3TSQK", "d351f95a94a9cd28bcf460ba7aaaaeca151f99a405c4d2ff2e5d9f177d4156c9"),
}
GROUPS = [f"AG{i:02d}" for i in range(1, 27)]
PORTFOLIO = "AGs01To26"
GCOUNT = 15
HOMES = GCOUNT * len(GROUPS)


def acquire(year, cache):
    file_id, _, expected = FILES[year]
    path = cache / f"{year}.tab"
    if not path.exists():
        url = f"https://dataverse.harvard.edu/api/access/datafile/{file_id}"
        response = requests.get(url, headers={"User-Agent": "NYC residential electricity academic data assessment"}, timeout=90)
        response.raise_for_status()
        if hashlib.sha256(response.content).hexdigest() != expected:
            raise ValueError(f"{year}: Dataverse tabular representation changed")
        with NamedTemporaryFile(dir=cache, delete=False) as temp:
            temp.write(response.content)
        Path(temp.name).replace(path)
    with path.open("rb") as stream:
        if hashlib.file_digest(stream, "sha256").hexdigest() != expected:
            raise ValueError(f"{year}: unexpected cached MFRED file")
    return path


def reduce_year(year, path):
    """An interval starts at t and uses registers t and t+15m in the SAME source file."""
    frame = pd.read_csv(path, sep="\t")
    frame.index = pd.to_datetime(frame.pop("DateTimeUTC"), utc=True)
    start = pd.Timestamp(f"{year}-01-01", tz=TZ).tz_convert("UTC")
    end = pd.Timestamp(f"{year+1}-01-01", tz=TZ).tz_convert("UTC")
    ticks = pd.date_range(start, end, freq="15min", inclusive="left")
    if not frame.index.equals(ticks) and not frame.index.equals(ticks.append(pd.DatetimeIndex([end]))):
        raise ValueError(f"{year}: missing or duplicate source timestamps")
    groups = GROUPS + [PORTFOLIO]
    p = frame[[x + "_kW" for x in groups]].set_axis(groups, axis=1)
    kwh = frame[[x + "_kWh" for x in groups]].set_axis(groups, axis=1)
    positive = p.gt(0).all(axis=1)
    endpoint = positive & positive.shift(-1, fill_value=False)
    change = kwh.shift(-1) - kwh
    finite = np.isfinite(change).all(axis=1)
    magnitude = change.ge(0).all(axis=1) & change.le(2.5).all(axis=1) & change[PORTFOLIO].gt(0)
    match = change[GROUPS].mean(axis=1).sub(change[PORTFOLIO]).abs().le(0.00005)
    valid = (endpoint & finite & magnitude & match).reindex(ticks)
    intervals = change.reindex(ticks).where(valid, axis=0)
    intervals[GROUPS] *= GCOUNT
    intervals[PORTFOLIO] *= HOMES
    hourly = intervals.resample("h").sum(min_count=4)
    hourly = hourly.rename(columns={PORTFOLIO: "actual_kwh", **{x: x + "_kwh" for x in GROUPS}})
    hourly["valid_quarters"] = valid.resample("h").sum().astype("int8")
    hourly.index.name = "timestamp_utc"
    endpoint = endpoint.reindex(ticks)
    ok_change = (finite & magnitude).reindex(ticks)
    coverage = dict(year=year, raw_rows=len(frame), nominal_quarters=len(ticks),
                    excluded_endpoint=int((~endpoint).sum()),
                    excluded_register_step=int((endpoint & ~ok_change).sum()),
                    excluded_group_disagreement=int((endpoint & ok_change & ~match.reindex(ticks)).sum()),
                    valid_quarters=int(valid.sum()), nominal_hours=len(hourly),
                    valid_register_hours=int(hourly.actual_kwh.notna().sum()))
    return hourly, coverage


def build(cache):
    cache.mkdir(parents=True, exist_ok=True)
    blocks, stats, sources = [], [], []
    for year, (file_id, doi, digest) in FILES.items():
        path = acquire(year, cache)
        hourly, coverage = reduce_year(year, path)
        blocks.append(hourly)
        stats.append(coverage)
        sources.append(dict(year=year, file_id=file_id, doi="10.7910/DVN/" + doi,
                            url=f"https://dataverse.harvard.edu/api/access/datafile/{file_id}",
                            tsv_sha256=digest, bytes=path.stat().st_size, license="CC0 1.0"))
    DATA.mkdir(parents=True, exist_ok=True)
    panel = pd.concat(blocks, verify_integrity=True)
    panel.to_parquet(DATA / "hourly.parquet", compression="zstd")
    pd.DataFrame(stats).to_csv(DATA / "coverage.csv", index=False)
    (DATA / "sources.json").write_text(json.dumps(sources, indent=2) + "\n")
    print(pd.DataFrame(stats).to_string(index=False))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache", type=Path, help="Optional annual TSV cache. Missing files are downloaded.")
    args = parser.parse_args()
    if args.cache:
        build(args.cache)
    else:
        with TemporaryDirectory(prefix="nyc-mfred-") as temp:
            build(Path(temp))
