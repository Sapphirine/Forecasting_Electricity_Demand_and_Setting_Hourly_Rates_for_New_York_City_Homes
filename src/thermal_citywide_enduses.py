"""Stage the hourly gross electricity displaced by modeled systems in the NYC thermal replay."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
import io
import json
from pathlib import Path
import tempfile

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

from src.citywide_inputs import INPUT, RAW, request_range
from src.ingest import DATA, HOURS

CACHE = RAW / "thermal-enduses"
END_USES = ("cooling", "cooling_fans_pumps", "heating", "heating_fans_pumps",
            "heating_hp_bkup", "heating_hp_bkup_fa")
FIELDS = [f"out.electricity.{end_use}.energy_consumption" for end_use in END_USES]


def projected_hvac(row, template):
    # The original citywide ingestion validated the physical quarter-hour clock and
    # ID for every version in this manifest. For remote objects pin both reads to
    # that same ETag; the footer determines the contiguous HVAC column byte range.
    url = template.format(household_id=row.household_id)
    tail_start, _, size, suffix, etag = request_range(url, f"bytes={row.suffix_start}-", row.etag)
    if (size != row.object_bytes or etag != row.etag or tail_start != row.suffix_start
            or hashlib.sha256(suffix).hexdigest() != row.suffix_sha256):
        raise ValueError(f"NY ResStock source changed for {row.household_id}")
    footer_len = int.from_bytes(suffix[-8:-4], "little") + 8
    metadata = pq.read_metadata(io.BytesIO(b"PAR1" + suffix[-footer_len:]))
    if metadata.num_row_groups != 1 or metadata.num_rows != 4 * len(HOURS):
        raise ValueError(f"Unexpected ResStock row groups for {row.household_id}")
    cols = [metadata.row_group(0).column(metadata.schema.names.index(col)) for col in FIELDS]
    starts = [col.dictionary_page_offset if col.has_dictionary_page else col.data_page_offset for col in cols]
    begin = min(starts)
    end = max(x + col.total_compressed_size for x, col in zip(starts, cols))
    left, right, size2, body, etag2 = request_range(url, f"bytes={begin}-{end-1}", row.etag)
    if (left, right, size2, etag2) != (begin, end, size, etag):
        raise ValueError(f"Incomplete HVAC range for {row.household_id}")
    buffer = io.BytesIO(b"PAR1")
    buffer.seek(begin)
    buffer.write(body)
    buffer.seek(tail_start)
    buffer.write(suffix)
    buffer.seek(0)
    return pq.ParquetFile(buffer).read(columns=FIELDS, use_threads=False)


def hourly_hvac(row, template, cache):
    cached = cache / f"{row.household_id}.npy"
    if cached.exists():
        return np.load(cached, allow_pickle=False)
    path = RAW / "profiles" / f"{row.household_id}-0.parquet"
    if path.is_file():
        with path.open("rb") as source:
            if hashlib.file_digest(source, "sha256").hexdigest() != row.full_sha256:
                raise ValueError(f"Changed original profile for {row.household_id}")
        table = pq.ParquetFile(path).read(columns=FIELDS, use_threads=False)
    else:
        table = projected_hvac(row, template)
    wh = np.zeros(4 * len(HOURS), dtype=np.int64)
    for col in FIELDS:
        values = 1000 * table[col].to_numpy()
        whole = np.rint(values)
        if not np.all(np.isfinite(values) & (values >= 0) & (np.abs(whole - values) < 0.001)):
            raise ValueError(f"Invalid submeter Wh at {row.household_id}, {col}")
        wh += whole.astype(np.int64)
    hourly = wh.reshape(-1, 4).sum(axis=1).astype(np.uint32)
    with tempfile.NamedTemporaryFile(dir=cache, delete=False) as file:
        np.save(file, hourly, allow_pickle=False)
    Path(file.name).replace(cached)
    return hourly


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, default=32)
    args = parser.parse_args()
    meta = pd.read_parquet(DATA / "thermal/dwelling_metadata.parquet")
    ids = meta.index[meta["in.hvac_cooling_type"].ne("None")]
    manifest = json.loads((INPUT / "manifest.json").read_text())
    path = INPUT / "source_manifest.parquet"
    with path.open("rb") as file:
        version = hashlib.file_digest(file, "sha256").hexdigest()
    if version != manifest["hashes"][path.name]:
        raise ValueError("Citywide source manifest differs from its release checksum")
    sources = pd.read_parquet(path).set_index("household_id").loc[ids]
    url = manifest["source_url"]
    cache = CACHE / version
    cache.mkdir(parents=True, exist_ok=True)
    total = np.zeros(len(HOURS), dtype=np.int64)
    with ThreadPoolExecutor(args.workers) as pool:
        for i, hourly in enumerate(pool.map(lambda row: hourly_hvac(row, url, cache), sources.reset_index().itertuples(index=False)), 1):
            total += hourly
            if i % 500 == 0:
                print(f"{i:,}/{len(ids):,} occupied, equipped dwellings", flush=True)
    annual = pd.read_parquet(INPUT / "annual_hourly.parquet").set_index("timestamp_utc")
    gross = annual.filter(regex="_baseline_wh$").sum(axis=1)
    pd.testing.assert_index_equal(gross.index, HOURS)
    if np.any(total > gross):
        raise ValueError("Negative citywide non-HVAC background")
    path = DATA / "thermal/citywide_equipped_hvac.parquet"
    with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as file:
        pd.DataFrame({"equipped_hvac_kwh": total / 1000.0}, index=HOURS).to_parquet(file, compression="zstd")
    Path(file.name).replace(path)
    print(f"Verified all {len(ids):,} equipped dwellings and {len(total):,} physical hours.", flush=True)


if __name__ == "__main__":
    main()
