"""Recover NYISO P-7 zonal forecasts from archived, conservatively lagged daily vintages."""

import argparse
import csv
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from datetime import date, datetime, timedelta
import io
from pathlib import Path
from zipfile import ZipFile

import pandas as pd

if not __package__:
    from _entrypoint import direct_script_package

    __package__ = direct_script_package()

from .ingest import DATA, NYISO, TZ, source
from .weather_forecast import cutoff_for_date

OUT = DATA / "forecast_upgrade"
CACHE = DATA / "raw" / "operator"
START, STOP = date(2014, 1, 1), date(2026, 10, 31)


def archive(month, offline):
    name = month.strftime("%Y%m01isolf_csv.zip")
    path = CACHE / name
    record = source(f"{NYISO}/isolf/{name}", path, offline)
    selected = {}
    with ZipFile(path) as zipfile:
        for entry in sorted(zipfile.namelist()):
            if not entry.endswith("isolf.csv"):
                continue
            first_delivery = datetime.strptime(Path(entry).name[:8], "%Y%m%d").date()
            # Replicate the buffered release proxy. See market_clock for an
            # independent civil-time extraction including same-file-day leads.
            modified = pd.Timestamp(
                datetime(*zipfile.getinfo(entry).date_time), tz="Etc/GMT+5"
            ).tz_convert("UTC")
            available = modified + pd.Timedelta(hours=12)
            days = defaultdict(list)
            with zipfile.open(entry) as stream:
                for row in csv.DictReader(
                    io.TextIOWrapper(stream, encoding="utf-8-sig")
                ):
                    stamp = datetime.strptime(row["Time Stamp"], "%m/%d/%Y %H:%M")
                    lead = (stamp.date() - first_delivery).days
                    if 1 <= lead <= 5 and START <= stamp.date() <= STOP:
                        days[stamp.date()].append((stamp, float(row["N.Y.C."])))
            for target, rows in days.items():
                index = pd.date_range(
                    pd.Timestamp(target, tz=TZ),
                    pd.Timestamp(target + timedelta(days=1), tz=TZ),
                    freq="h",
                    inclusive="left",
                )
                if [ts.to_pydatetime().replace(tzinfo=None) for ts in index] != [
                    ts for ts, _ in rows
                ]:
                    continue
                values = [v for _, v in rows]
                if not all(0 < v < 40000 for v in values):
                    continue
                key = (target, first_delivery)
                if key in selected:
                    raise ValueError(f"Duplicate archived vintage {key}")
                selected[key] = (values, available)
    return record, selected


def compare_forecasts(rebuilt, saved):
    """Compare both vintage rules for every physical hour, including both DST folds."""
    if (
        rebuilt.empty
        or not rebuilt.index.is_unique
        or not rebuilt.index.is_monotonic_increasing
    ):
        raise ValueError("Expected a nonempty panel with a single row per UTC hour")
    if rebuilt.isna().any().any():
        raise ValueError(
            "Forecasts, source dates and buffered release times are required"
        )
    pd.testing.assert_frame_equal(
        rebuilt, saved, check_exact=True, check_freq=False, check_like=False
    )


def main(offline, check=False):
    # A verification must not initiate downloads or refresh a missing source log.
    if check:
        offline = True
    else:
        OUT.mkdir(exist_ok=True, parents=True)
    months = pd.date_range("2013-12-01", "2026-10-01", freq="MS")
    with ThreadPoolExecutor(5) as pool:
        results = list(pool.map(lambda m: archive(m, offline), months))
    fingerprints = pd.DataFrame([record for record, _ in results]).sort_values("path")
    manifest = OUT / "operator_sources.csv"
    if check or manifest.exists():
        keys = ["path", "url", "sha256", "bytes"]
        pd.testing.assert_frame_equal(
            fingerprints[keys].reset_index(drop=True), pd.read_csv(manifest)[keys]
        )
    else:
        fingerprints.to_csv(manifest, index=False)
    arrays = {}
    for _, rows in results:
        if not arrays.keys().isdisjoint(rows):
            raise ValueError("Duplicate P-7 vintage in two monthly archives")
        arrays.update(rows)
    frames = []
    for dt in pd.date_range(START, STOP):
        d = dt.date()
        times = pd.date_range(
            pd.Timestamp(d, tz=TZ),
            pd.Timestamp(d + timedelta(days=1), tz=TZ),
            freq="h",
            inclusive="left",
        ).tz_convert("UTC")
        f = pd.DataFrame(index=times)
        for minimum, prefix in [(1, "operator"), (2, "older")]:
            f[prefix + "_mw"] = float("nan")
            f[prefix + "_file_date"] = None
            f[prefix + "_available_utc"] = pd.Series(
                pd.NaT, index=times, dtype="datetime64[ns, UTC]"
            )
            for lead in range(minimum, 6):
                first_delivery = d - timedelta(days=lead)
                entry = arrays.get((d, first_delivery))
                if entry is not None and entry[1] < cutoff_for_date(d):
                    f[prefix + "_mw"] = entry[0]
                    f[prefix + "_file_date"] = first_delivery.isoformat()
                    f[prefix + "_available_utc"] = entry[1]
                    break
        frames.append(f)
    out = pd.concat(frames).rename_axis("timestamp_utc")
    target = OUT / "operator.parquet"
    if check:
        compare_forecasts(out, pd.read_parquet(target))
        print(
            f"Verified both P-7 series, release times and source dates for each of "
            f"{len(out):,} physical hours from {len(months)} monthly archives."
        )
    else:
        out.to_parquet(target, compression="zstd")
        print(
            f"{len(out)} delivery hours, {out.operator_mw.notna().sum()} with eligible "
            f"operator forecasts, {len(months)} monthly archives."
        )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--offline", action="store_true")
    p.add_argument(
        "--check",
        action="store_true",
        help="Reconstruct both saved series offline without writing files",
    )
    args = p.parse_args()
    main(args.offline, args.check)
