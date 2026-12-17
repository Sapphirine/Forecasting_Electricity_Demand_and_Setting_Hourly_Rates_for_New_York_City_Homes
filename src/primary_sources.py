"""Rebuild the 100-home study from selected ResStock columns and actual market files.

The clean scratch directory initially contains no processed panels, prices,
predictions or policy results. --project-profiles additionally requires the
full upstream Parquet cache. The portable projections are never written to
the user's raw cache.
"""

import argparse
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile

import numpy as np
import pandas as pd

from .ingest import DATA, ENERGY_COLS, METADATA, cohort, hourly_household
from .weather_alignment import MODEL_TEMP

ROOT = DATA.parent
COLUMNS = ["timestamp", "bldg_id", *ENERGY_COLS, MODEL_TEMP]
EXTRACT = DATA / "primary"
PROFILE_PATH = "raw/resstock/profiles/"


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def files():
    entries = pd.concat(
        [
            pd.read_csv(DATA / "processed" / (name + ".csv"))
            for name in ("source_manifest", "interval_sources")
        ],
        ignore_index=True,
    )
    if entries.path.duplicated().any() or len(entries) != 165:
        raise ValueError("Expected 141 original sources and 24 distinct interval files")
    return entries.set_index("path")


def checked(path, sha):
    if path.is_symlink() or not path.is_file() or digest(path) != sha:
        raise ValueError(f"Source differs from recorded SHA-256 for {path}")
    return path


def roster(records):
    meta = "raw/resstock/" + METADATA
    selection, available = cohort(checked(DATA / meta, records.at[meta, "sha256"]), 100)
    codes = selection.household_id.to_list()
    expected = {f"{PROFILE_PATH}{i}-0.parquet" for i in codes}
    if available != 12854 or expected != set(
        records.index[records.index.str.startswith(PROFILE_PATH)]
    ):
        raise ValueError("Different primary household sample")
    return codes


def project_profiles(folder, pilot=False):
    """Copy only source fields in use, retaining unrounded numeric values and end timestamps."""
    records = files()
    ids = roster(records)
    if pilot:
        ids = ids[:2]
    folder.mkdir(exist_ok=False, parents=True)
    rows = []
    for home in ids:
        name = f"{home}-0.parquet"
        url = PROFILE_PATH + name
        raw = checked(DATA / url, records.at[url, "sha256"])
        projection = folder / name
        original = pd.read_parquet(raw, columns=COLUMNS)
        if (
            len(original) != 35040
            or not (original.index == home).all()
            or not np.isfinite(original[MODEL_TEMP]).all()
        ):
            raise ValueError(f"Invalid {name}")
        original.to_parquet(
            projection, compression="zstd", compression_level=9, index=True
        )
        pd.testing.assert_frame_equal(
            pd.read_parquet(projection, columns=COLUMNS), original, check_exact=True
        )
        a, audit = hourly_household(projection, home)
        b, upstream = hourly_household(raw, home)
        pd.testing.assert_frame_equal(a, b, check_exact=True)
        if audit != upstream:
            raise ValueError(f"Inconsistent end-use totals for {name}")
        rows.append(
            dict(
                household_id=home,
                original=url,
                original_sha256=records.at[url, "sha256"],
                projection=name,
                sha256=digest(projection),
                readings=len(original),
                **audit,
            )
        )
    pd.DataFrame(rows).to_csv(folder / "projection.csv", index=False)
    print(
        f"Matched all {len(COLUMNS)} selected columns from {len(rows) * 35040:,} source records exactly."
    )


def stage(scratch):
    records = files()
    ids = roster(records)
    projection = pd.read_csv(EXTRACT / "projection.csv")
    if (
        ids != projection.household_id.to_list()
        or not projection.readings.eq(35040).all()
    ):
        raise ValueError("Unexpected projection roster or meter lengths")
    for row in projection.itertuples():
        filename = f"{row.household_id}-0.parquet"
        if (
            row.projection != filename
            or row.original != PROFILE_PATH + filename
            or row.original_sha256 != records.at[row.original, "sha256"]
        ):
            raise ValueError(f"Projection without a source match: {filename}")
        records.at[row.original, "sha256"] = row.sha256
    for item, sha in records.sha256.items():
        if (
            not item.startswith(("raw/resstock/", "raw/nyiso/", "raw/noaa/"))
            or ".." in Path(item).parts
        ):
            raise ValueError("Invalid local source path")
        source = (
            EXTRACT / Path(item).name if item.startswith(PROFILE_PATH) else DATA / item
        )
        target = scratch / "data" / item
        target.parent.mkdir(exist_ok=True, parents=True)
        shutil.copyfile(checked(source, sha), target)
    weather = scratch / "data/weather"
    weather.mkdir()
    for airport in ("klga", "kjfk"):
        name = airport + "_gfs_mos.csv.gz"
        shutil.copyfile(DATA / "weather" / name, weather / name)
    shutil.copytree(
        ROOT / "src",
        scratch / "src",
        ignore=shutil.ignore_patterns("__pycache__", "*.pyc"),
    )
    (scratch / "scripts").mkdir()
    for check in ("check_forecasts", "verify_study", "compare_replays"):
        script = Path("scripts") / (check + ".py")
        shutil.copyfile(ROOT / script, scratch / script)
    if (scratch / "data/processed").exists() or (scratch / "outputs").exists():
        raise ValueError("Scratch checkout must start without processed values")


def compare(path, rel):
    a, b = ROOT / rel, path / rel
    if a.suffix == ".json":
        if json.loads(a.read_text()) != json.loads(b.read_text()):
            raise ValueError(f"Mismatch in source audit {rel}")
    else:
        read = pd.read_parquet if a.suffix == ".parquet" else pd.read_csv
        pd.testing.assert_frame_equal(read(a), read(b), check_exact=True, obj=rel)


def replay(scratch, study):
    stage(scratch)
    env = dict(
        os.environ,
        PYTHONDONTWRITEBYTECODE="1",
        CUDA_VISIBLE_DEVICES="",
        OPENBLAS_NUM_THREADS="1",
        MKL_NUM_THREADS="1",
        OMP_NUM_THREADS="1",
        MPLCONFIGDIR=str(scratch / "mpl"),
    )
    env.pop("PYTHONPATH", None)

    def run(*args):
        print("Rebuilding", *args, flush=True)
        subprocess.run([sys.executable, *args], cwd=scratch, env=env, check=True)

    run("-m", "src.ingest", "--offline")
    run("-m", "src.market_intervals", "--offline")
    run("-m", "src.weather_forecast")
    run("-m", "src.weather_alignment")
    run("-m", "src.validate_alignment", "--write")
    for name in (
        "cohort.csv",
        "context.parquet",
        "households.parquet",
        "pal_intervals.parquet",
        "realtime_intervals.parquet",
        "quality.json",
        "interval_quality.json",
        "alignment.json",
    ):
        compare(scratch, "data/processed/" + name)
    for name in ("day_ahead.parquet", "day_ahead_jfk.parquet"):
        compare(scratch, "data/weather/" + name)
    compare(scratch, "outputs/forecast/model_weather_alignment.csv")
    print(
        "Matched original roster, 876,000 meter-hours, 8,760 prices and loads, dispatch, weather and joins."
    )
    if study:
        run("-m", "src.forecast")
        run("-m", "src.simulate")
        run("-m", "src.settlement_diagnostics", "--rebuild-quarter-inputs")
        compare(scratch, "outputs/policy/quarterhour_inputs.parquet")
        run("scripts/check_forecasts.py")
        run("scripts/verify_study.py")
        run("scripts/compare_replays.py", str(ROOT), str(scratch))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument(
        "--project-profiles",
        type=Path,
        help="New directory for projections from the original raw cache",
    )
    mode.add_argument(
        "--pilot",
        action="store_true",
        help="Project and verify two complete profiles from the raw cache",
    )
    mode.add_argument(
        "--study",
        action="store_true",
        help="Refit the main study from scratch and reprice every bill",
    )
    args = parser.parse_args()
    if args.project_profiles:
        project_profiles(args.project_profiles)
    else:
        with tempfile.TemporaryDirectory(prefix="nyc-grid-inputs-") as tmp:
            root = Path(tmp)
            if args.pilot:
                project_profiles(root / "pilot", pilot=True)
            else:
                replay(root, args.study)


if __name__ == "__main__":
    main()
