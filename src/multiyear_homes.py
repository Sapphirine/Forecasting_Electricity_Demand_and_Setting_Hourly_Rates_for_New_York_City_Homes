"""Select matching occupied models by static characteristics and aggregate two actual weather years."""

import argparse
from hashlib import sha256

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

if not __package__:
    from _entrypoint import direct_script_package
    __package__ = direct_script_package()

from .ingest import NYC
from .multiyear_sources import INPUT, RAW, RES_YEARS, acquire, profile_specs

SIZE = 250
ATTRS = [
    "in.county",
    "in.vacancy_status",
    "in.geometry_building_type_recs",
    "in.geometry_floor_area",
    "in.heating_fuel",
    "in.tenure",
    "in.vintage",
    "in.occupants",
]


def select_cohort(size=SIZE):
    meta = [
        pd.read_parquet(RAW / f"NY_metadata_{year}.parquet", columns=["bldg_id", *ATTRS]).set_index("bldg_id")
        for year in RES_YEARS
    ]
    joined = meta[0].join(meta[1], how="inner", rsuffix="_2018", validate="one_to_one")
    same = np.logical_and.reduce([joined[c].astype(str).eq(joined[c + "_2018"].astype(str)) for c in ATTRS])
    eligible = joined.loc[
        same & joined["in.county"].isin(NYC) & joined["in.vacancy_status"].eq("Occupied"), ATTRS
    ]
    ids = sorted(eligible.index, key=lambda i: sha256(f"6893-paired:{i}".encode()).hexdigest())[:size]
    if len(ids) != size:
        raise ValueError("Insufficient eligible matched NY dwellings")
    return eligible.loc[ids], len(eligible)


def aggregate(cohort):
    series = []
    for year in RES_YEARS:
        expected = pd.date_range(f"{year}-01-01 00:15", periods=365 * 96, freq="15min")
        total = np.zeros(len(expected), dtype=float)
        for i in cohort.index:
            pf = pq.ParquetFile(RAW / f"profiles_{year}/{i}-0.parquet")
            col = next(
                c
                for c in pf.schema.names
                if c
                in (
                    "out.electricity.total.energy_consumption",
                    "out.electricity.total.energy_consumption..kwh",
                )
            )
            df = pf.read(columns=["bldg_id", "timestamp", col]).to_pandas()
            if not df.bldg_id.eq(i).all():
                raise ValueError(f"Model ID mismatch inside source file for {year} model {i}")
            if not pd.DatetimeIndex(df.timestamp).as_unit("ns").equals(expected):
                raise ValueError(
                    f"Unexpected interval timestamps for {year} model {i}: {df.timestamp.iloc[[0, -1]]}"
                )
            values = df[col].to_numpy(dtype=float)
            if not np.isfinite(values).all() or (values < 0).any():
                raise ValueError(f"Invalid energy for {year} model {i}")
            total += values
        utc = (expected[::4] - pd.Timedelta(minutes=15) + pd.Timedelta(hours=5)).tz_localize("UTC")
        series.append(pd.Series(total.reshape(-1, 4).sum(axis=1), index=utc, name="residential_kwh"))
    return pd.concat(series).rename_axis("timestamp_utc")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--offline", action="store_true")
    args = p.parse_args()
    cohort, n = select_cohort()
    cohort.to_csv(INPUT / "paired_models.csv")
    print(f"Matched {len(cohort)} from {n} comparable occupied NYC models", flush=True)
    acquire(profile_specs(cohort.index), args.offline, "residential_sources.csv", 10)
    aggregate(cohort).reset_index().to_parquet(INPUT / "residential.parquet", index=False, compression="zstd")
