"""Stage dwelling-level equipped HVAC, wet appliance and upgrade-12 source meters."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
from pathlib import Path
from tempfile import NamedTemporaryFile, TemporaryDirectory

import numpy as np
import pandas as pd

from .ingest import DATA, HOURS, RELEASE
from .thermal_citywide_enduses import CACHE, END_USES, hourly_hvac
from .thermal_enduses import MAY, upgrade_profile

OUT = DATA / "thermal/bilevel"
UPGRADE_CACHE = DATA / "raw/resstock/bilevel_upgrade12"


def save_array(path, **arrays):
    with NamedTemporaryFile(dir=path.parent, delete=False) as stream:
        np.savez_compressed(stream, **arrays)
    Path(stream.name).replace(path)


def stage_cooling(roster):
    meta = pd.read_parquet(DATA / "thermal/dwelling_metadata.parquet").loc[roster]
    equipped = meta["in.hvac_cooling_type"].ne("None")
    manifest = json.loads((DATA / "citywide/manifest.json").read_text())
    pin = manifest["hashes"]["source_manifest.parquet"]
    source_path = DATA / "citywide/source_manifest.parquet"
    with source_path.open("rb") as source:
        if hashlib.file_digest(source, "sha256").hexdigest() != pin:
            raise ValueError("Baseline meter manifest changed")
    rows = pd.read_parquet(source_path).set_index("household_id").loc[roster[equipped]]
    hvac = np.zeros((len(roster), len(HOURS)), dtype=np.uint32)
    cache = CACHE / pin
    cache.mkdir(parents=True, exist_ok=True)
    for index, row in zip(np.flatnonzero(equipped), rows.reset_index().itertuples(index=False)):
        hvac[index] = hourly_hvac(row, manifest["source_url"], cache)
    reference = pd.read_parquet(DATA / "thermal/citywide_equipped_hvac.parquet").equipped_hvac_kwh
    np.testing.assert_array_equal(hvac.sum(0), np.rint(reference.to_numpy() * 1000).astype(np.uint64))
    save_array(OUT / "cooling.npz", household_id=roster, hvac_wh=hvac)


def cached_upgrade(home):
    path = UPGRADE_CACHE / f"{home}.npz"
    if not path.is_file():
        e, thermal, etag = upgrade_profile(home, wet_appliances=True)
        hvac = sum(e[field] for field in END_USES)
        if np.any(e["wet_wh"] + hvac > e["total"]):
            raise ValueError(f"Appliance plus HVAC exceeds gross meter for {home}.")
        save_array(path, household_id=home, total_wh=e["total"], wet_wh=e["wet_wh"],
                   hvac_wh=hvac, may_heat_kwhth=thermal[MAY],
                   may_heat_kwh=(e["heating"] + e["heating_hp_bkup"])[MAY] / 1000,
                   source_etag=etag)
    return path


def stage_upgrade(roster, workers):
    UPGRADE_CACHE.mkdir(parents=True, exist_ok=True)
    tags = []
    with TemporaryDirectory(dir=OUT) as scratch:
        scratch = Path(scratch)
        meters = {key: np.lib.format.open_memmap(scratch / f"{key}.npy", mode="w+",
                  dtype=np.int32, shape=(len(roster), len(HOURS)))
                  for key in ("total_wh", "wet_wh", "hvac_wh")}
        may = {key: np.empty((MAY.sum(), len(roster))) for key in ("may_heat_kwh", "may_heat_kwhth")}
        with ThreadPoolExecutor(max_workers=workers) as pool:
            for j, path in enumerate(pool.map(cached_upgrade, roster)):
                with np.load(path, allow_pickle=False) as source:
                    if source["household_id"] != roster[j]:
                        raise ValueError(f"Wrong dwelling in {path}")
                    for key, values in meters.items():
                        values[j] = source[key]
                    for key, values in may.items():
                        values[:, j] = source[key]
                    tags.append((int(roster[j]), str(source["source_etag"])))
                if (j + 1) % 500 == 0:
                    print(f"Upgrade 12 source profiles verified: {j+1:,}/{len(roster):,}", flush=True)
        original = np.load(DATA / "electrification/upgrade12_households_wh.npz")
        positions = pd.Index(roster).get_indexer(original["household_id"])
        for key in ("total_wh", "wet_wh"):
            np.testing.assert_array_equal(meters[key][positions].T, original[key])
        save_array(OUT / "upgrade12.npz", household_id=roster, **meters)
        for key, values in may.items():
            pd.DataFrame(values, index=HOURS[MAY], columns=roster).to_parquet(OUT / f"{key}.parquet")
        manifest = dict(source=f"{RELEASE}/timeseries_individual_buildings/by_state/upgrade=12/state=NY/",
                        profiles=tags)
        (OUT / "upgrade12_source.json").write_text(json.dumps(manifest, separators=(",", ":")) + "\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("scenario", choices=("cooling", "upgrade12"))
    parser.add_argument("--workers", type=int, default=32)
    args = parser.parse_args()
    roster = pd.read_csv(DATA / "citywide/cohort.csv").household_id.to_numpy()
    OUT.mkdir(exist_ok=True, parents=True)
    if args.scenario == "cooling":
        stage_cooling(roster)
    else:
        stage_upgrade(roster, args.workers)


if __name__ == "__main__":
    main()
