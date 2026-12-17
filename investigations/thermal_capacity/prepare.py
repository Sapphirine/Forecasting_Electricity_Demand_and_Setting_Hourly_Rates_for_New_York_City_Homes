"""Validate the public ResStock source and stage only equipment and sharing fields."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from tempfile import NamedTemporaryFile
from urllib.request import urlopen

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
FILES = HERE / "inputs"
URL = (
    "https://oedi-data-lake.s3.amazonaws.com/nrel-pds-building-stock/"
    "end-use-load-profiles-for-us-building-stock/2024/resstock_amy2018_release_2"
)
PREFIX = "metadata_and_annual_results/by_state/state=NY/parquet/"
BASE = "NY_baseline_metadata_and_annual_results.parquet"
UP = "NY_upgrade12_metadata_and_annual_results.parquet"
DICT = "data_dictionary.tsv"
PIN = {
    BASE: "3b4bb80da5bde0cfa1ffc2294fc00ee8466994b33b160e3d1de2e6b315144c3d",
    UP: "d8d81158ed92f9d2527d5bd70df3a8b3b901948d524c4cb0936166fc67d34cee",
    DICT: "fd6433334bd0e9a47fdd650eb22afd9aac047236ee3877af151c5c849d37908a",
}
COOL = "out.params.size_cooling_system_primary_k_btu_h"
HEAT = "out.params.size_heating_system_primary_k_btu_h"
BACK = "out.params.size_heat_pump_backup_primary_k_btu_h"
SHARED = "in.hvac_has_shared_system"
TYPE = "upgrade.hvac_cooling_efficiency"
SPACE = "in.hvac_cooling_partial_space_conditioning"
# International Table Btu. Convert thousand Btu per hour to thermal kW.
KBTU_H_TO_KW = 1055.05585262 / 3600


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def require(ok, message):
    if not ok:
        raise ValueError(message)


def sources(fetch):
    FILES.mkdir(parents=True, exist_ok=True)
    where = {}
    receipt = {}
    for name, pin in PIN.items():
        location = ROOT / "data/raw/resstock" / name
        if not location.is_file():
            location = FILES / name
        url = f"{URL}/" + ("" if name == DICT else PREFIX) + name
        if not location.is_file() and fetch:
            with (
                urlopen(url, timeout=90) as response,
                NamedTemporaryFile(dir=FILES, delete=False) as tmp,
            ):
                while piece := response.read(1024 * 1024):
                    tmp.write(piece)
            path = Path(tmp.name)
            if digest(path) != pin:
                path.unlink()
                raise ValueError(f"Unexpected download for {name}")
            path.replace(location)
        if not location.is_file():
            raise FileNotFoundError(f"{name} absent. Pass --fetch to retrieve the public file.")
        require(digest(location) == pin, f"Unexpected source bytes for {name}")
        where[name] = location
        receipt[name] = dict(url=url, sha256=pin, bytes=location.stat().st_size)
    return where, receipt


def stage(fetch=False, *, rebuild=False):
    where, receipt = sources(fetch)
    fields = pd.read_csv(where[DICT], sep="\t").set_index("field_name")
    for field in (COOL, HEAT, BACK):
        require(fields.loc[field, "units"] == "kBtu/h", f"Unexpected units for {field}")
    ids = pd.Index(pd.read_csv(ROOT / "data/citywide/cohort.csv").household_id)
    require(len(ids) == 12854 and ids.is_unique, "Invalid roster")
    x = pd.DataFrame(index=ids)
    for s, code, source in (("cooling", 0, BASE), ("upgrade12", 12, UP)):
        # Exclude annual loads, peak, performance and unmet-hours outcomes by construction.
        columns = ["upgrade", SHARED, COOL, HEAT, BACK]
        columns += ["in.hvac_cooling_type", SPACE] if code == 0 else ["applicability", TYPE]
        raw = pd.read_parquet(where[source], columns=columns)
        require(raw.index.is_unique and raw.index.name == "bldg_id", "Expected unique dwelling IDs")
        h = raw.loc[ids]
        require(h.upgrade.eq(code).all(), "Mismatched package")
        require(
            h[SHARED].isin(["None", "Heating Only", "Cooling Only", "Heating and Cooling"]).all(),
            "Unexpected shared system classification",
        )
        if code == 0:
            x["baseline_shared"] = h[SHARED].to_numpy()
            x["cooled_space"] = h[SPACE].to_numpy()
            require((h[COOL].eq(0) == h[SPACE].eq("None")).all(), "Inconsistent cooling coverage")
            require((h[COOL].gt(0) == h["in.hvac_cooling_type"].ne("None")).all(), "AC flags changed")
        else:
            require(
                (x["baseline_shared"] == h[SHARED].to_numpy()).all(), "Changed baseline sharing tags"
            )
            app = h.applicability.to_numpy(dtype=bool)
            require(
                np.array_equal(app, h[TYPE].isin(["Ducted Heat Pump", "Non-Ducted Heat Pump"])),
                "Upgrade type disagrees with applicability",
            )
            require(np.array_equal(app, h[BACK].gt(0)), "Backup sizes disagree with applicability")
            require((h.loc[app, [COOL, HEAT, BACK]] > 0).all().all(), "Incomplete upgrade sizes")
            x["upgrade12_applicable"] = app
            x["upgrade12_type"] = h[TYPE].fillna("Unchanged").to_numpy()
        for field, col in ((COOL, "cool"), (HEAT, "heat"), (BACK, "backup")):
            values = h[field].to_numpy(dtype=float)
            require(np.isfinite(values).all() and (values >= 0).all(), f"Bad system size for {field}")
            x[f"{s}_{col}_kwth"] = values * KBTU_H_TO_KW
    x["cooling_eligible"] = (x.cooling_cool_kwth > 0) & (x.cooling_heat_kwth > 0)
    x["upgrade12_eligible"] = x.upgrade12_applicable
    x["common_unshared"] = x.cooling_eligible & x.upgrade12_eligible & x.baseline_shared.eq("None")
    x["original_full"] = x.cooled_space.eq("100% Conditioned")
    full = HERE / "equipment.parquet"
    if rebuild:
        x.to_parquet(full, compression="zstd")
    else:
        pd.testing.assert_frame_equal(pd.read_parquet(full), x, check_dtype=False, atol=1e-12, rtol=0)
    summary = dict(
        sources=receipt,
        converter=KBTU_H_TO_KW,
        households=len(x),
        household_id_order_sha256=hashlib.sha256(ids.to_numpy(dtype="<i8").tobytes()).hexdigest(),
        equipment_sha256=digest(full),
        equipment_logical_sha256=hashlib.sha256(x.to_csv(float_format="%.12g").encode()).hexdigest(),
        baseline_shared=x.baseline_shared.value_counts().to_dict(),
        upgraded=x.upgrade12_type.value_counts().to_dict(),
        eligible_cooling=int(x.cooling_eligible.sum()),
        eligible_upgrade12=int(x.upgrade12_eligible.sum()),
        common_unshared=int(x.common_unshared.sum()),
    )
    if rebuild:
        (HERE / "equipment.json").write_text(json.dumps(summary, indent=2) + "\n")
    else:
        require(
            summary == json.loads((HERE / "equipment.json").read_text()), "Metadata receipt mismatch"
        )
    return summary


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--fetch", action="store_true")
    p.add_argument(
        "--rebuild", action="store_true", help="Refresh the staged extract instead of comparing it"
    )
    args = p.parse_args()
    print(json.dumps(stage(args.fetch, rebuild=args.rebuild), indent=2))
