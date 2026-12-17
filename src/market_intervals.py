"""Validate the hourly settlement convention against 2018 real-time dispatch intervals."""
from __future__ import annotations

import argparse
import json
import zipfile
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pandas as pd

if not __package__:
    from _entrypoint import direct_script_package
    __package__ = direct_script_package()

from .ingest import DATA, HOURS, NYISO, TZ, source


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--offline", action="store_true")
    args = parser.parse_args()
    out = DATA / "processed"
    products = {"realtime": ("_zone", "LBMP ($/MWHr)", "rt_usd_mwh"),
                "pal": ("", "Load", "zone_load_mw")}
    tasks = []
    for product, (suffix, _, _) in products.items():
        for month in range(1, 13):
            filename = f"2018{month:02d}01{product}{suffix}_csv.zip"
            tasks.append((f"{NYISO}/{product}/{filename}", DATA / "raw/nyiso" / filename))
    with ThreadPoolExecutor(4) as executor:
        manifest = list(executor.map(lambda pair: source(*pair, args.offline), tasks))
    manifest_file = out / "interval_sources.csv"
    checks = pd.DataFrame(manifest).set_index("path")
    if manifest_file.exists():
        current = pd.read_csv(manifest_file).set_index("path").sha256
        if not current.equals(checks.sha256):
            raise ValueError("Cached interval data differs from the frozen source manifest.")
    checks.to_csv(manifest_file)
    official = pd.read_parquet(out / "context.parquet").set_index("timestamp_utc")
    # Reconstruct source interval boundaries. P-24A records label the dispatch interval END.
    # PAL publishes successive power samples. Left-hold between readings for the comparison.
    audit = {}
    for product, (suffix, value, column) in products.items():
        frames = []
        for path in sorted((DATA / "raw/nyiso").glob(f"2018*01{product}{suffix}_csv.zip")):
            with zipfile.ZipFile(path) as archive:
                for daily in sorted(archive.namelist()):
                    with archive.open(daily) as f:
                        rows = pd.read_csv(f)
                    nyc = rows.loc[rows.PTID.eq(61761) & rows.Name.eq("N.Y.C.")]
                    wall = pd.DatetimeIndex(pd.to_datetime(nyc["Time Stamp"]))
                    if "Time Zone" in nyc:
                        offsets = nyc["Time Zone"].map({"EDT": 4, "EST": 5})
                        stamps = (wall + pd.to_timedelta(offsets.to_numpy(), unit="h")).tz_localize("UTC")
                    else:
                        stamps = wall.tz_localize(TZ, ambiguous="infer").tz_convert("UTC")
                    frames.append(pd.Series(nyc[value].to_numpy(dtype=float), index=stamps, name=column))
        data = pd.concat(frames)
        if not data.index.is_monotonic_increasing or data.index.has_duplicates:
            raise ValueError(f"Duplicate or unordered {product} readings.")
        missing = int(data.isna().sum())
        if product == "pal":
            # Retain the last valid sample until the next valid one, including a missing reading.
            data = data.dropna()
        elif missing:
            raise ValueError(f"Missing dispatch price for {product}")
        last_end = HOURS[-1] + pd.Timedelta(hours=1)
        if product == "realtime":
            end = data.index
            start = pd.DatetimeIndex([HOURS[0]]).append(end[:-1])
        else:
            start = data.index
            end = start[1:].append(pd.DatetimeIndex([last_end]))
        dur = (end-start).total_seconds().to_numpy()
        if start[0] != HOURS[0] or end[-1] != last_end or (dur <= 0).any():
            raise ValueError(f"Broken interval boundaries in {product}")
        intervals = pd.DataFrame({"timestamp_utc": start, "interval_end_utc": end,
                                  "duration_seconds": dur, column: data.values})
        intervals.to_parquet(out / f"{product}_intervals.parquet", index=False, compression="zstd")
        # The hour boundary may occur inside a real dispatch interval. Integrate via cumulative
        # price × seconds (or MW × seconds) and interpolate at the exact UTC hour boundaries.
        boundaries = start.append(end[-1:])
        seconds = (boundaries - HOURS[0]).total_seconds().to_numpy()
        running = np.r_[0., np.cumsum(data.values * dur)]
        on_hours = np.interp(np.arange(len(HOURS) + 1) * 3600., seconds, running)
        integrated = np.diff(on_hours) / 3600.
        difference = integrated - official[column].to_numpy()
        audit[product] = {"source_rows": len(data) + missing, "null_source_readings": missing, "max_interval_minutes": round(float(dur.max()/60), 2),
                          "intervals_over_10_minutes": int((dur > 600).sum()),
                          "intervals_below_five_minutes": int((dur < 300).sum()),
                          "mean_absolute_difference_vs_official_hourly": float(np.mean(abs(difference))),
                          "max_absolute_difference_vs_official_hourly": float(np.max(abs(difference))),
                          "negative_intervals": int((data.values < 0).sum())}
    (out / "interval_quality.json").write_text(json.dumps(audit, indent=2) + "\n")
    print(json.dumps(audit, indent=2))


if __name__ == "__main__":
    main()
