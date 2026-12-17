"""Construct portable matched-home electricity inputs and purchase-eligible features."""

import argparse
from hashlib import file_digest

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

if not __package__:
    from _entrypoint import direct_script_package

    __package__ = direct_script_package()

from .residential_contest import DATA, design, inputs

TABLE = DATA / "household_neural/household_electricity.npz"
MODELS = DATA / "multiyear/paired_models.csv"
YEARS = (2012, 2018)


def extract():
    meta = pd.read_csv(MODELS)
    registry = pd.read_csv(DATA / "multiyear/residential_sources.csv").set_index("path")
    portfolio = pd.read_parquet(DATA / "multiyear/residential.parquet")
    payload = {"ids": meta.bldg_id.to_numpy()}
    for yr in YEARS:
        total = np.empty((8760, len(meta)), dtype="float32")
        thermal = np.empty((*total.shape, 2), dtype="float32") if yr == 2012 else None
        physical = pd.date_range(f"{yr}-01-01 00:15", periods=35040, freq="15min")
        for j, home in enumerate(meta.bldg_id):
            name = f"raw/multiyear/profiles_{yr}/{home}-0.parquet"
            path = DATA / name
            with path.open("rb") as stream:
                if (
                    file_digest(stream, "sha256").hexdigest()
                    != registry.at[name, "sha256"]
                ):
                    raise ValueError(f"Source fingerprint mismatch for {name}")
            pf = pq.ParquetFile(path)
            kinds = ["total"] if thermal is None else ["total", "heating", "cooling"]
            cols = [
                next(
                    c
                    for c in pf.schema.names
                    if c
                    in (
                        f"out.electricity.{k}.energy_consumption",
                        f"out.electricity.{k}.energy_consumption..kwh",
                    )
                )
                for k in kinds
            ]
            d = pf.read(columns=["timestamp", "bldg_id", *cols]).to_pandas()
            if (
                not pd.DatetimeIndex(d.timestamp).as_unit("ns").equals(physical)
                or not d.bldg_id.eq(home).all()
            ):
                raise ValueError(f"Invalid model or interval clock for {name}")
            arr = (
                d[cols]
                .to_numpy(dtype="float64")
                .reshape(8760, 4, len(cols))
                .sum(axis=1)
            )
            if not np.isfinite(arr).all() or (arr < 0).any():
                raise ValueError(f"Invalid end-use energy for {name}")
            total[:, j] = arr[:, 0]
            if thermal is not None:
                thermal[:, j, :] = arr[:, 1:]
        pos = 0 if yr == 2012 else 8760
        np.testing.assert_allclose(
            total.sum(axis=1, dtype="float64"),
            portfolio.residential_kwh.iloc[pos : pos + 8760],
            rtol=2e-7,
            atol=1e-5,
        )
        payload[f"total{yr}"] = total
        if thermal is not None:
            if (thermal.sum(axis=2) > total + 0.001).any():
                raise ValueError("Space-conditioning energy exceeds the home's total")
            payload["thermal2012"] = thermal
    TABLE.parent.mkdir(exist_ok=True, parents=True)
    np.savez_compressed(TABLE, **payload)
    print(
        f"Wrote {TABLE.stat().st_size / 2**20:.1f} MiB; all 500 model-years match their source hashes.",
        flush=True,
    )


def load():
    frame = inputs("paired250")
    meta = pd.read_csv(MODELS, dtype=str)
    with np.load(TABLE, allow_pickle=False) as values:
        np.testing.assert_array_equal(meta.bldg_id.astype(int), values["ids"])
        demand = np.concatenate([values["total2012"], values["total2018"]])
        thermal = values["thermal2012"]
    np.testing.assert_allclose(
        demand.sum(axis=1, dtype="float64"), frame.actual, atol=1e-5, rtol=2e-7
    )
    static = pd.get_dummies(
        meta.drop(columns=["bldg_id", "in.vacancy_status"]), dtype="float32"
    ).to_numpy()
    # All weather features come from the archived cycle eligible for that delivery day.
    matrices, _, valid = design(frame, True, strict_cutoff=False)
    shared = matrices["sky"].filter(regex=r"^(?!load_)").to_numpy(dtype="float32")
    history = []
    for start in (0, 8760):
        f = frame.iloc[start : start + 8760]
        y = pd.DataFrame(demand[start : start + 8760], index=f.index)
        # Latest hourly interval at 04:00 began at 03:00. All 48h and longer
        # physical lags finish before the cutoff, including both DST transitions.
        last = pd.DatetimeIndex(f.decision_utc) - pd.Timedelta(hours=1)
        if (last >= f.index).any() or (
            (f.index - pd.Timedelta(hours=48) + pd.Timedelta(hours=1)) > f.decision_utc
        ).any():
            raise ValueError("Household history crosses a purchase cutoff")
        lags = [y.shift(24 * d) for d in (2, 3, 7)]
        same = sum(y.shift(24 * d) for d in range(2, 8)) / 6
        for span in (24, 72):
            lags.append(y.rolling(span).mean().reindex(last))
        lags.append(same)
        history.append(np.stack([a.to_numpy(dtype="float32") for a in lags], axis=2))
    h = np.concatenate(history)
    if not np.isfinite(h[valid]).all() or not np.isfinite(shared[valid]).all():
        raise ValueError("Missing eligible predictors")
    return frame, valid, demand, thermal, static, shared, h


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.parse_args()
    extract()
