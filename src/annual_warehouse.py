"""Recreate and compare the measured scan inputs, including storage-independent column hashes."""

import argparse
from hashlib import sha256
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

from .gpu_system_engines import file_sha, subset_reference
from .panel_audit import ROOT, reference
from .partition_benchmark import stage_city


CLOUD = ROOT / "outputs/gpu_benchmark/gcp_cloud"
RECORD = ROOT / "outputs/validation/spark/annual-columns.csv"
TYPES = {
    "timestamp_utc": (pa.timestamp("ns", tz="UTC"), "<i8"),
    "household_id": (pa.int32(), "<i4"),
    "baseline_kwh": (pa.float64(), "<f8"),
    "flexible_kwh": (pa.float64(), "<f8"),
}
PREFIX = {
    100_000: CLOUD.parent / "engine_prefix_reference.parquet",
    250_000: CLOUD / "prefix_250000.parquet",
}


def decoded(path, batch_size=262144):
    """Hash each ordered column without depending on row groups or compression."""
    parquet = pq.ParquetFile(path)
    expected = pa.schema([(name, value[0]) for name, value in TYPES.items()])
    if not parquet.schema_arrow.equals(expected):
        raise ValueError(f"Unexpected scan schema in {path}")
    hashes = {name: sha256() for name in TYPES}
    count = 0
    for batch in parquet.iter_batches(batch_size=batch_size):
        count += batch.num_rows
        for name, (dtype, storage) in TYPES.items():
            column = batch.column(name)
            if column.null_count:
                raise ValueError(f"Null {name} in {path}")
            if pa.types.is_timestamp(dtype):
                column = column.cast(pa.int64())
            values = column.to_numpy(zero_copy_only=True).astype(storage, copy=False)
            if pa.types.is_floating(dtype) and not np.isfinite(values).all():
                raise ValueError(f"Nonfinite {name} in {path}")
            hashes[name].update(values.tobytes())
    return {
        "rows": count,
        **{name + "_sha256": h.hexdigest() for name, h in hashes.items()},
    }


def records(folder):
    return pd.DataFrame(
        [
            dict(month=n, **decoded(folder / f"month={n:02d}/part.parquet"))
            for n in range(1, 13)
        ]
    )


def verify(folder, require_archive=False):
    manifest = json.loads((CLOUD / "tile_manifest.json").read_text(encoding="utf-8"))
    original = {
        folder / f"month={row['month']:02d}/part.parquet": row["sha256"]
        for row in manifest["files"]
    }
    for homes, source in PREFIX.items():
        path = folder / f"prefix_{homes}.parquet"
        original[path] = manifest["layouts"][str(homes)]["prefix_sha256"]
        if file_sha(source) != original[path]:
            raise ValueError(f"Unverified reference for {homes} profiles")
        pd.testing.assert_frame_equal(
            pd.read_parquet(path),
            pd.read_parquet(source),
            check_exact=True,
            check_freq=False,
        )
    table = records(folder)
    pd.testing.assert_frame_equal(table, pd.read_csv(RECORD), check_exact=True)
    if table.rows.sum() != 112601040 or len(original) != 14:
        raise ValueError("Incomplete benchmark inputs")
    changed = [
        str(p.relative_to(folder)) for p, h in original.items() if file_sha(p) != h
    ]
    print(
        "Verified 112,601,040 decoded rows and both prefix ledgers, "
        f"{len(original) - len(changed)}/14 byte-identical files ({pa.cpp_build_info.package_kind})."
    )
    if changed:
        message = f"Serialization differs for {', '.join(changed)}. Use the recorded Arrow build for staging."
        if require_archive:
            raise ValueError(message)
        print(message)
    return changed


def build(folder, require_archive):
    folder.mkdir(parents=True)
    stage_city(folder, annual=True)
    hours = reference("citywide12854").index
    for homes in PREFIX:
        subset_reference(hours, homes).to_parquet(folder / f"prefix_{homes}.parquet")
    verify(folder, require_archive)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument(
        "--output", type=Path, help="Retain the rebuilt files in a new directory"
    )
    modes.add_argument(
        "--check", type=Path, help="Check a previously generated directory"
    )
    parser.add_argument(
        "--require-archive",
        action="store_true",
        help="Also require exact original Parquet bytes",
    )
    args = parser.parse_args()
    if args.check:
        verify(args.check, args.require_archive)
    elif args.output:
        build(args.output, args.require_archive)
    else:
        with TemporaryDirectory(prefix="nyc-annual-") as work:
            build(Path(work) / "annual", args.require_archive)


if __name__ == "__main__":
    main()
