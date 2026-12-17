"""Project just the physical clock, ID, and baseline energy from 500 new building-years."""

from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.fs as fs
import pyarrow.parquet as pq

if not __package__:
    from _entrypoint import direct_script_package
    __package__ = direct_script_package()

from .multiyear_homes import select_cohort
from .multiyear_sources import INPUT, profile_specs

OUT = INPUT.parent / "residential_replication"


def extract(task, filesystem):
    year, home, url = task
    key = url.removeprefix("https://oedi-data-lake.s3.amazonaws.com/")
    with filesystem.open_input_file("oedi-data-lake/" + key) as f:
        info = f.metadata() or {}
        source = pq.ParquetFile(f)
        columns = [
            k
            for k in source.schema.names
            if k
            in (
                "out.electricity.total.energy_consumption..kwh",
                "out.electricity.total.energy_consumption",
            )
        ]
        if len(columns) != 1:
            raise ValueError(f"Missing or ambiguous electricity column: {url}")
        table = source.read(
            columns=["timestamp", "bldg_id", columns[0]], use_threads=False
        )
        kwh = table[columns[0]].to_numpy().astype("<f8")
        expected = pd.date_range(f"{year}-01-01 00:15", periods=35040, freq="15min")
        stamps = pd.DatetimeIndex(table["timestamp"].to_numpy()).as_unit("ns")
        if not (
            stamps.equals(expected)
            and (table["bldg_id"].to_numpy() == home).all()
            and np.isfinite(kwh).all()
            and (kwh >= 0).all()
        ):
            raise ValueError(f"Model/physical clock/energy check failed at {url}.")
        digest = sha256(kwh.tobytes()).hexdigest()
        record = dict(
            year=year,
            bldg_id=home,
            url=url,
            bytes=f.size(),
            energy_column=columns[0],
            etag=info["ETag"].decode(),
            version_id=info["VersionId"].decode(),
            quarter_hour_kwh_sha256=digest,
        )
    return record, kwh.reshape(8760, 4).sum(axis=1)


def main():
    ranked, _ = select_cohort(500)
    initial = pd.read_csv(INPUT / "paired_models.csv").bldg_id
    np.testing.assert_array_equal(ranked.index[:250], initial)
    sample = ranked.iloc[250:].copy()
    specs = [
        (int(file.parent.name[-4:]), int(file.name.split("-")[0]), url)
        for url, file in profile_specs(sample.index)
    ]
    store = fs.S3FileSystem(region="us-west-2", anonymous=True)
    totals = {2012: np.zeros(8760), 2018: np.zeros(8760)}
    manifest = []
    with ThreadPoolExecutor(max_workers=10) as workers:
        for record, values in workers.map(lambda task: extract(task, store), specs):
            totals[record["year"]] += values
            manifest.append(record)
    OUT.mkdir(exist_ok=True, parents=True)
    sample.to_csv(OUT / "models.csv")
    records = pd.DataFrame(manifest)
    existing = OUT / "sources.csv"
    if existing.exists():
        old = pd.read_csv(existing)
        pd.testing.assert_frame_equal(
            old[["url", "quarter_hour_kwh_sha256"]],
            records[["url", "quarter_hour_kwh_sha256"]],
        )
    records.to_csv(existing, index=False)
    parts = [
        pd.Series(
            kwh,
            index=pd.date_range(
                f"{year}-01-01 05:00", periods=8760, freq="h", tz="UTC"
            ),
        )
        for year, kwh in totals.items()
    ]
    pd.concat(parts).rename("residential_kwh").rename_axis(
        "timestamp_utc"
    ).reset_index().to_parquet(OUT / "hourly.parquet", index=False, compression="zstd")
    print("Checked 500 model-years across 250 distinct additional dwelling models.")


if __name__ == "__main__":
    main()
