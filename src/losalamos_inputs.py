"""Build a compact longitudinal meter panel from checksum-checked Los Alamos archive members."""

import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
import io
import json
from pathlib import Path
import re
import struct
import tempfile
import time
from zipfile import ZipFile
import zlib

import numpy as np
import pandas as pd
import requests

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data/losalamos"
CACHE = ROOT / "data/raw/losalamos"
URL = "https://zenodo.org/api/records/4312086/files/LADPU.zip/content"
ARCHIVE_BYTES = 1820137834
ARCHIVE_MD5 = "6e221b2825bc9234ebf16c645acf0c8f"
DIRECTORY_SHA256 = "90d90f2207f0ec60cb82c8690e12c82dcfa15bac18d90375269da4817143bf9f"
HOURS = pd.date_range("2014-01-01", "2020-01-01", freq="h", inclusive="left")
TZ = "America/Denver"


def transition_days():
    midnights = pd.date_range("2013-01-01", "2020-01-02", freq="D", tz=TZ)
    lengths = midnights[1:] - midnights[:-1]
    return midnights[:-1][lengths != pd.Timedelta(days=1)].tz_localize(None)


def read_range(start, stop):
    for attempt in range(4):
        try:
            r = requests.get(URL, headers={"Range": f"bytes={start}-{stop - 1}"}, timeout=60)
            r.raise_for_status()
            if (
                r.status_code != 206
                or r.headers.get("Content-Range") != f"bytes {start}-{stop - 1}/{ARCHIVE_BYTES}"
            ):
                raise ValueError("The server did not return the requested ZIP byte range")
            if len(r.content) != stop - start:
                raise ValueError("Truncated archive range")
            return r.content
        except requests.RequestException:
            if attempt == 3:
                raise
            time.sleep(2**attempt)


def members():
    tail = read_range(ARCHIVE_BYTES - 65536, ARCHIVE_BYTES)
    footer = tail.rfind(b"PK\x05\x06")
    _, _, _, _, _, length, offset, _ = struct.unpack("<4s4H2IH", tail[footer : footer + 22])
    central = read_range(offset, ARCHIVE_BYTES)
    if hashlib.sha256(central).hexdigest() != DIRECTORY_SHA256:
        raise ValueError("The archive central directory differs from the reviewed public release")
    with tempfile.TemporaryFile() as sparse:
        sparse.seek(offset)
        sparse.write(central)
        sparse.seek(0)
        with ZipFile(sparse) as archive:
            items = sorted(archive.infolist(), key=lambda x: x.header_offset)
    ends = {a.header_offset: b.header_offset for a, b in zip(items, items[1:])}
    ends[items[-1].header_offset] = offset
    numeric = []
    for item in items:
        match = re.fullmatch(r"LADPU/(\d+)\.csv", item.filename)
        if match:
            meter = int(match[1])
            order = hashlib.sha256(f"EECS6893-LADPU-v1:{meter}".encode()).hexdigest()
            numeric.append((order, meter, item, ends[item.header_offset]))
    if len(numeric) != len({m for _, m, _, _ in numeric}):
        raise ValueError("Duplicate anonymous meter IDs in archive")
    return sorted(numeric), hashlib.sha256(central).hexdigest()


def raw_meter(cache, meter, zipinfo, stop):
    packed = cache / f"{meter}.deflate"
    if packed.exists():
        blob = packed.read_bytes()
    else:
        member = read_range(zipinfo.header_offset, stop)
        fields = struct.unpack("<4s5H3I2H", member[:30])
        if (
            fields[0] != b"PK\x03\x04"
            or fields[3] != 8
            or member[30 : 30 + fields[-2]].decode() != zipinfo.filename
        ):
            raise ValueError("Unexpected local ZIP member")
        start = 30 + fields[-2] + fields[-1]
        blob = member[start : start + zipinfo.compress_size]
    raw = zlib.decompress(blob, -15)
    if len(raw) != zipinfo.file_size or zlib.crc32(raw) != zipinfo.CRC:
        raise ValueError(f"Invalid source CRC or byte size for meter {meter}")
    if not packed.exists():
        stage = packed.with_suffix(".part")
        stage.write_bytes(blob)
        stage.replace(packed)
    return raw


def clean_meter(task):
    seq, (_, meter, item, stop), cache = task
    raw = raw_meter(cache, meter, item, stop)
    df = pd.read_csv(io.BytesIO(raw))
    stat = dict(
        rank=seq,
        meter_id=meter,
        source_rows=len(df),
        bytes=len(raw),
        crc32=f"{item.CRC:08x}",
        sha256=hashlib.sha256(raw).hexdigest(),
    )
    if not df.METER_FID.dropna().eq(meter).all() or df.METER_FID.isna().any():
        raise ValueError(f"Source ID mismatch for {meter}")
    stamp = pd.to_datetime(df.INTERVAL_TIME, format="%d-%b-%Y %H:%M:%S", errors="coerce")
    aligned = stamp.notna() & stamp.eq(stamp.dt.floor("15min"))
    read = pd.to_numeric(df.INTERVAL_READ, errors="coerce")
    values = pd.DataFrame({"time": stamp - pd.Timedelta(minutes=15), "reading": read})
    values = values.loc[aligned].drop_duplicates().set_index("time")
    conflicts = values.index.duplicated(keep=False)
    stat.update(
        untimed_rows=int(
            df.INTERVAL_TIME.str.fullmatch(r"\d{2}-[A-Za-z]{3}-\d{2}", na=False).sum()
        ),
        off_clock_rows=int((~aligned).sum()),
        identical_duplicate_rows=int(aligned.sum() - len(values)),
        conflicting_quarters=int(values.index[conflicts].nunique()),
    )
    values = values.loc[~conflicts, "reading"].sort_index()
    valid = values.between(0, 25)
    stat.update(invalid_values=int((~valid).sum()), zeros=int(values.eq(0).sum()))
    values = values[valid]
    hourly = values.resample("h").sum(min_count=4) if len(values) else pd.Series(dtype=float)
    hourly = hourly.reindex(HOURS)
    ordinary = ~HOURS.normalize().isin(transition_days())
    hourly.loc[~ordinary] = np.nan
    coverage = [(hourly[ordinary & (HOURS.year == yr)].notna().mean()) for yr in (2014, 2015, 2016)]
    # Compare the first anonymously ranked meter's daily totals against its independent
    # start/end register fields. This is a unit/convention check; it never selects a meter.
    if seq == 1:
        register = df.assign(time=stamp - pd.Timedelta(minutes=15))
        register = register.loc[register.time.dt.year.eq(2014)].drop_duplicates(
            ["time", "START_READ", "END_READ", "INTERVAL_READ"]
        )
        register = register.loc[
            ~register.time.duplicated(keep=False) & register.INTERVAL_READ.between(0, 25)
        ]
        daily = register.groupby(register.time.dt.normalize()).agg(
            n=("time", "count"),
            energy=("INTERVAL_READ", "sum"),
            first=("START_READ", "first"),
            last=("END_READ", "first"),
            starts=("START_READ", "nunique"),
            ends=("END_READ", "nunique"),
        )
        daily = daily.loc[daily.n.eq(96) & daily.starts.eq(1) & daily.ends.eq(1)]
        difference = (daily.energy - (daily["last"] - daily["first"])).abs()
        stat.update(
            register_days_2014=len(daily),
            register_median_abs_difference=difference.median(),
            register_p95_abs_difference=difference.quantile(0.95),
            register_max_abs_difference=difference.max(),
        )
    stat.update(
        coverage_2014=coverage[0],
        coverage_2015=coverage[1],
        coverage_2016=coverage[2],
        eligible=min(coverage[:2]) >= 0.90,
    )
    # Interval readings are precision-limited decimal meter values; retain them at float32 precision.
    return stat, hourly.astype("float32") if stat["eligible"] else None


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache", type=Path, default=CACHE)
    parser.add_argument("--workers", type=int, default=3)
    args = parser.parse_args()
    args.cache.mkdir(parents=True, exist_ok=True)
    DATA.mkdir(parents=True, exist_ok=True)
    all_meters, digest = members()
    tasks = [(i, entry, args.cache) for i, entry in enumerate(all_meters[:128], 1)]
    stats, panel = [], {}
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        for stat, series in pool.map(clean_meter, tasks):
            stats.append(stat)
            if series is not None:
                panel[str(stat["meter_id"])] = series
    if not panel:
        raise ValueError("No drawn meter passed the frozen training-year coverage requirement")
    readings = pd.DataFrame(panel, index=HOURS)
    readings.index.name = "hour_start_meter_clock"
    readings.to_parquet(DATA / "hourly.parquet", compression="zstd")
    pd.DataFrame(stats).to_csv(DATA / "sample_audit.csv", index=False)
    meta = dict(
        doi="10.5061/dryad.m0cfxpp2c",
        file_url=URL,
        archive_bytes=ARCHIVE_BYTES,
        publisher_archive_md5=ARCHIVE_MD5,
        access="central directory and sampled members, verified member CRC32",
        directory_and_footer_sha256=digest,
        numeric_members=len(all_meters),
        drawn=len(tasks),
        included=len(panel),
        rows=len(readings),
        present_meter_hours=int(readings.count().sum()),
        license="CC0 1.0",
        date_axis="quarter-hour ends; published timezone offsets unavailable",
        units="kWh interpreted from INTERVAL_READ",
        file_sha256=hashlib.sha256((DATA / "hourly.parquet").read_bytes()).hexdigest(),
    )
    (DATA / "source.json").write_text(json.dumps(meta, indent=2) + "\n")
    print(json.dumps(meta, indent=2))


if __name__ == "__main__":
    main()
