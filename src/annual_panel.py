"""Build or verify portable annual ResStock panels without changing fit cutoffs.

Development ends before June 30. Test starts July 1. This separately staged
day closes the annual *systems* panel. Each home is verified against its
original annual two-channel Wh digest before a single row is yielded.
"""

import argparse
import json
from hashlib import sha256
import numpy as np
import pandas as pd

from .panel_audit import ROOT, TZ, reference

CITY = ROOT / "data/citywide"
CACHE = ROOT / "data/raw/resstock/citywide-hourly"
BRIDGE = CITY / "embargo_day.npz"
KEYS = ["baseline_wh", "flexible_wh"]


def sources():
    source = CITY / "source_manifest.parquet"
    pinned = json.loads((CITY / "manifest.json").read_text())["hashes"][source.name]
    if sha256(source.read_bytes()).hexdigest() != pinned:
        raise ValueError("Unknown meter manifest")
    hashes = pd.read_parquet(source).set_index("household_id").hourly_wh_sha256
    roster = pd.read_csv(CITY / "cohort.csv").household_id.to_numpy()
    np.testing.assert_array_equal(roster, hashes.index)
    if not hashes.index.is_unique or len(hashes) != 12854:
        raise ValueError("Incomplete roster")
    return hashes


def check_panel(home, values, expected):
    if (
        values.shape != (2, 8760)
        or values.dtype.kind != "u"
        or (values[1] > values[0]).any()
    ):
        raise ValueError(f"Invalid household profile {home}")
    if sha256(values.astype("<u4").tobytes()).hexdigest() != expected:
        raise ValueError(f"Annual Wh hash mismatch for {home}")


def bridge():
    hashes = sources()
    hours = reference("citywide12854").index
    day = hours.tz_convert(TZ).strftime("%Y-%m-%d") == "2018-06-30"
    rows = []
    for home, expected in hashes.items():
        with np.load(CACHE / f"{home}.npz", allow_pickle=False) as f:
            values = f["values"]
            check_panel(home, values, expected)
            rows.append(values[:, day])
    np.savez_compressed(
        BRIDGE,
        household_id=hashes.index.to_numpy(),
        values=np.stack(rows),
        utc_ns=hours[day].as_unit("ns").asi8,
    )


def batches(roster, hours):
    if not hours.equals(reference("citywide12854").index):
        raise ValueError("Expected the full physical year in UTC")
    hashes = sources()
    np.testing.assert_array_equal(hashes.index[: len(roster)], roster)
    with np.load(BRIDGE, allow_pickle=False) as data:
        np.testing.assert_array_equal(data["household_id"], hashes.index)
        june = hours.tz_convert(TZ).strftime("%Y-%m-%d") == "2018-06-30"
        np.testing.assert_array_equal(data["utc_ns"], hours[june].as_unit("ns").asi8)
        extra = data["values"]
    # Preserve the 256-home writes of the original annual Parquet layout.
    pending = np.empty((256, 2, 8760), dtype=np.uint32)
    offset = start = 0
    for file in sorted(CITY.glob("households-*.npz")):
        if offset >= len(roster):
            break
        with (
            np.load(CITY / "development" / file.name, allow_pickle=False) as before,
            np.load(file, allow_pickle=False) as after,
        ):
            ids = before["household_id"]
            np.testing.assert_array_equal(ids, after["household_id"])
            np.testing.assert_array_equal(ids, hashes.index[offset : offset + len(ids)])
            values = np.concatenate(
                [
                    np.stack([before[k] for k in KEYS], axis=1),
                    extra[offset : offset + len(ids)],
                    np.stack([after[k] for k in KEYS], axis=1),
                ],
                axis=2,
            )
        for home, data in zip(ids, values, strict=True):
            if offset >= len(roster):
                break
            check_panel(home, data, hashes.iloc[offset])
            pending[offset - start] = data
            offset += 1
            if offset - start == len(pending) or offset == len(roster):
                chunk = pending[: offset - start]
                yield roster[start:offset], chunk[:, 0], chunk[:, 1]
                pending = np.empty_like(pending)
                start = offset
    if offset != len(roster):
        raise ValueError("Missing annual blocks")


def check():
    ref = reference("citywide12854")
    sums = np.zeros((len(ref), 2), dtype=np.int64)
    for _, base, flex in batches(sources().index.to_numpy(), ref.index):
        sums[:, 0] += base.sum(axis=0, dtype=np.int64)
        sums[:, 1] += flex.sum(axis=0, dtype=np.int64)
    np.testing.assert_array_equal(sums, ref[KEYS])
    print(
        "Verified 12,854 individual annual hashes, 112,601,040 home-hours and all hourly Wh totals."
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--from-cache",
        action="store_true",
        help="Stage June 30 from the local raw hourly cache",
    )
    args = parser.parse_args()
    if args.from_cache:
        bridge()
    check()
