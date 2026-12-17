"""Verify the matched annual source meters and distinguish them from simulated holdout peaks."""
import argparse
import hashlib
import json

import numpy as np
import pandas as pd

from .ingest import DATA, HOURS, TZ
from .thermal_bilevel_inputs import OUT


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def seasonal_peaks(wh):
    local = HOURS.tz_convert(TZ)
    values = {}
    for name, months in (("summer", (6, 7, 8)), ("winter", (12, 1, 2))):
        ix = np.flatnonzero(local.month.isin(months))
        peak = ix[np.argmax(wh[ix])]
        values[name + "_peak_kw"] = int(wh[peak]) / 1000
        values[name + "_peak_local"] = local[peak].isoformat()
    values["winter_to_summer"] = values["winter_peak_kw"] / values["summer_peak_kw"]
    return values


def measure():
    ids = pd.Index(pd.read_csv(DATA / "citywide/cohort.csv").household_id)
    assert ids.is_unique and len(ids) == 12854 and len(HOURS) == 8760
    manifest = json.loads((OUT / "upgrade12_source.json").read_text())
    assert "upgrade=12/state=NY" in manifest["source"]
    np.testing.assert_array_equal([row[0] for row in manifest["profiles"]], ids)
    assert all(tag.strip('"') for _, tag in manifest["profiles"])
    with np.load(OUT / "cooling.npz") as panel:
        np.testing.assert_array_equal(panel["household_id"], ids)
        metered = panel["hvac_wh"]
        recorded = pd.read_parquet(DATA / "thermal/citywide_equipped_hvac.parquet")
        pd.testing.assert_index_equal(recorded.index, HOURS, check_names=False)
        np.testing.assert_array_equal(metered.sum(0), np.rint(1000 * recorded.equipped_hvac_kwh))
        del metered
    with np.load(DATA / "electrification/upgrade12_households_wh.npz") as original, np.load(OUT / "upgrade12.npz") as panel:
        np.testing.assert_array_equal(panel["household_id"], ids)
        primary = ids.get_indexer(original["household_id"])
        assert len(primary) == 100 and (primary >= 0).all()
        gross = panel["total_wh"]
        wet = panel["wet_wh"]
        hvac = panel["hvac_wh"]
        for meter in (gross, wet, hvac):
            assert meter.shape == (len(ids), len(HOURS)) and np.issubdtype(meter.dtype, np.integer)
        for start in range(0, len(ids), 256):
            rows = slice(start, start + 256)
            assert (wet[rows] >= 0).all() and (hvac[rows] >= 0).all()
            assert (wet[rows].astype(np.int64) + hvac[rows] <= gross[rows]).all()
        np.testing.assert_array_equal(gross[primary].T, original["total_wh"])
        np.testing.assert_array_equal(wet[primary].T, original["wet_wh"])
        peaks = seasonal_peaks(gross.sum(0, dtype=np.int64))
        primary_peaks = seasonal_peaks(original["total_wh"].sum(1, dtype=np.int64))
    paths = sorted(OUT / name for name in ("cooling.npz", "upgrade12.npz", "may_heat_kwh.parquet",
                                          "may_heat_kwhth.parquet", "upgrade12_source.json"))
    return dict(hours=len(HOURS), homes=len(ids), source_objects=len(manifest["profiles"]),
                matched_original_homes=len(primary), year=2018,
                citywide_upgrade12=peaks, original_100_upgrade12=primary_peaks,
                sha256={p.name: digest(p) for p in paths})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    results = measure()
    path = OUT / "source_audit.json"
    if args.check:
        if results != json.loads(path.read_text()):
            raise ValueError("Archived household meters differ from the source audit")
    else:
        path.write_text(json.dumps(results, indent=2) + "\n")
    print(f"Verified {results['homes']:,} paired yearlong profiles. "
          f"Citywide annual winter/summer peak ratio {results['citywide_upgrade12']['winter_to_summer']:.3f}.")


if __name__ == "__main__":
    main()
