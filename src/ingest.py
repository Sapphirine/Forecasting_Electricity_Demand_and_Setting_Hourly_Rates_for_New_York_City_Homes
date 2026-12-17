"""Build the frozen 2018 NYC hourly portfolio and its independent market/weather context."""
from __future__ import annotations

import argparse
import hashlib
import json
import tempfile
import time
import zipfile
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
import requests

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
RELEASE = ("https://oedi-data-lake.s3.amazonaws.com/nrel-pds-building-stock/"
           "end-use-load-profiles-for-us-building-stock/2024/resstock_amy2018_release_2")
METADATA = "NY_baseline_metadata_and_annual_results.parquet"
NYISO = "https://mis.nyiso.com/public/csv"
NOAA = "https://noaa-global-hourly-pds.s3.amazonaws.com"
NYC = {"G3600050", "G3600470", "G3600610", "G3600810", "G3600850"}
STATIONS = {"lga": "72503014732", "jfk": "74486094789"}
TZ = "America/New_York"
HOURS = pd.date_range("2018-01-01 05:00", periods=8760, freq="h",
                      tz="UTC", name="timestamp_utc")
END_USES = ["total", "dishwasher", "clothes_washer", "clothes_dryer"]
ENERGY_COLS = [f"out.electricity.{use}.energy_consumption" for use in END_USES]
META_FIELDS = {"in.county": "county_id", "in.county_name": "county",
               "in.geometry_building_type_recs": "dwelling_type",
               "in.heating_fuel": "heating_fuel", "in.vacancy_status": "occupancy"}
MARKETS = {"damlbmp": ("_zone", "LBMP ($/MWHr)", "da_usd_mwh"),
           "rtlbmp": ("_zone", "LBMP ($/MWHr)", "rt_usd_mwh"),
           "palIntegrated": ("", "Integrated Load", "zone_load_mw")}


def source(url: str, path: Path, offline: bool) -> dict:
    """Cache a complete object atomically; pinned builds additionally verify its checksum."""
    if not path.is_file():
        if offline:
            raise FileNotFoundError(f"Missing offline input {path}")
        path.parent.mkdir(parents=True, exist_ok=True)
        for attempt in range(4):
            temporary = None
            try:
                with requests.get(url, stream=True, timeout=(15, 90)) as response:
                    response.raise_for_status()
                    with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as f:
                        temporary = Path(f.name)
                        for block in response.iter_content(1024 * 256):
                            f.write(block)
                temporary.replace(path)
                break
            except requests.RequestException:
                if attempt == 3:
                    raise
                time.sleep(2 ** attempt)
            finally:
                if temporary is not None:
                    temporary.unlink(missing_ok=True)
    with path.open("rb") as f:
        checksum = hashlib.file_digest(f, "sha256").hexdigest()
    return {"path": str(path.relative_to(DATA)), "url": url,
            "bytes": path.stat().st_size, "sha256": checksum,
            "retrieved_utc": datetime.fromtimestamp(path.stat().st_mtime, timezone.utc).isoformat()}


def cohort(metadata_path: Path, n: int) -> tuple[pd.DataFrame, int]:
    meta = pd.read_parquet(metadata_path, columns=list(META_FIELDS)).rename(columns=META_FIELDS)
    eligible = meta.loc[meta.county_id.isin(NYC) & meta.occupancy.eq("Occupied")].copy()
    # A stable hash ranking makes every smaller cohort a prefix of the larger cohort.
    eligible["sample_rank"] = [hashlib.sha256(f"6893:{i}".encode()).hexdigest()
                               for i in eligible.index]
    if not 1 <= n <= len(eligible):
        raise ValueError(f"Choose 1 through {len(eligible)} occupied NYC profiles")
    frame = eligible.sort_values("sample_rank").head(n).drop(columns="sample_rank")
    return frame.rename_axis("household_id").reset_index(), len(eligible)


def profile_sources(raw: Path, households: pd.DataFrame):
    for household_id in households.household_id:
        filename = f"{household_id}-0.parquet"
        path = raw / "resstock/profiles" / filename
        url = f"{RELEASE}/timeseries_individual_buildings/by_state/upgrade=0/state=NY/{filename}"
        yield url, path


def context_sources(raw: Path):
    for market, (suffix, _, _) in MARKETS.items():
        for month in range(1, 13):
            filename = f"2018{month:02d}01{market}{suffix}_csv.zip"
            yield f"{NYISO}/{market}/{filename}", raw / "nyiso" / filename
    for station in STATIONS.values():
        for year in [2018, 2019]:  # Late evening on Dec 31 in NYC falls in Jan 1 UTC.
            yield f"{NOAA}/{year}/{station}.csv", raw / "noaa" / f"{year}-{station}.csv"


def hourly_household(path: Path, household_id: int) -> tuple[pd.DataFrame, dict]:
    raw = pd.read_parquet(path, columns=["timestamp", "bldg_id", *ENERGY_COLS])
    ids = raw["bldg_id"] if "bldg_id" in raw else raw.index
    if ids.isna().any() or not (ids == household_id).all():
        raise ValueError(f"Profile ID mismatch for {path}")
    # Published timestamps are end labels in fixed Eastern STANDARD time, including summer.
    start = pd.DatetimeIndex(raw.timestamp).tz_localize("Etc/GMT+5").tz_convert("UTC") - pd.Timedelta(minutes=15)
    expected = pd.date_range(HOURS[0], periods=len(HOURS) * 4, freq="15min")
    if not start.equals(expected):
        raise ValueError(f"Invalid or missing 15-minute timestamps in {path}")
    energy = raw[ENERGY_COLS].to_numpy(dtype=np.float64)
    if not np.isfinite(energy).all() or (energy < 0).any():
        raise ValueError(f"Invalid kWh in {path}")
    baseline = energy[:, 0]
    flexible = energy[:, 1:].sum(axis=1)
    # Published end uses and totals are independently rounded to three decimal places.
    if (flexible > baseline + .0021).any():
        raise ValueError(f"End-use sum exceeds total beyond rounding tolerance in {path}")
    clamped = np.minimum(flexible, baseline)
    baseline_hourly = baseline.reshape(-1, 4).sum(axis=1)
    flexible_hourly = clamped.reshape(-1, 4).sum(axis=1)
    if not np.isclose(baseline_hourly.sum(), baseline.sum(), rtol=0, atol=1e-8):
        raise ValueError(f"Energy imbalance in {path}")
    frame = pd.DataFrame({"timestamp_utc": HOURS, "household_id": household_id,
                          "baseline_kwh": baseline_hourly, "flexible_kwh": flexible_hourly})
    return frame, {"raw_kwh": float(baseline.sum()), "flexible_kwh": float(clamped.sum()),
                   "clamp_count": int((flexible > baseline + 1e-9).sum())}


def market_series(raw: Path, market: str) -> pd.Series:
    suffix, column, output = MARKETS[market]
    days = []
    for path in sorted((raw / "nyiso").glob(f"2018*01{market}{suffix}_csv.zip")):
        with zipfile.ZipFile(path) as files:
            for name in sorted(files.namelist()):
                if not name.endswith(".csv"):
                    continue
                with files.open(name) as f:
                    rows = pd.read_csv(f)
                nyc = rows.loc[(rows.PTID == 61761) & rows.Name.eq("N.Y.C.")].copy()
                stamps = pd.DatetimeIndex(pd.to_datetime(nyc["Time Stamp"]))
                if "Time Zone" in nyc:
                    if not nyc["Time Zone"].isin(["EDT", "EST"]).all():
                        raise ValueError(f"Invalid time zone in {name}")
                    offsets = nyc["Time Zone"].map({"EDT": 4, "EST": 5})
                    utc = (stamps + pd.to_timedelta(offsets.to_numpy(), unit="h")).tz_localize("UTC")
                    if not utc.tz_convert(TZ).tz_localize(None).equals(stamps):
                        raise ValueError(f"NYISO time zone disagrees with delivery date in {name}")
                else:
                    # Archived price rows retain chronological order through the repeated fall hour.
                    utc = stamps.tz_localize(TZ, ambiguous="infer").tz_convert("UTC")
                days.append(pd.Series(nyc[column].to_numpy(dtype=float), index=utc, name=output))
    if not days:
        raise ValueError(f"No Zone J source rows for {market}")
    result = pd.concat(days)
    if not result.index.equals(HOURS) or not np.isfinite(result.values).all():
        raise ValueError(f"Incomplete or duplicate Zone J records in {market}")
    return result


def observed_weather(raw: Path, station: str) -> tuple[pd.DataFrame, dict]:
    rows = pd.concat([pd.read_csv(raw / "noaa" / f"{y}-{station}.csv",
                                  usecols=["DATE", "STATION", "REPORT_TYPE", "TMP", "DEW"])
                      for y in [2018, 2019]], ignore_index=True)
    if not rows.STATION.astype(str).eq(str(station)).all():
        raise ValueError(f"Weather station ID mismatch for {station}")
    rows["observed_at"] = pd.to_datetime(rows.DATE, utc=True)
    rows = rows.loc[(rows.observed_at >= HOURS[0]) &
                    (rows.observed_at < HOURS[-1] + pd.Timedelta(hours=1)) &
                    rows.REPORT_TYPE.str.strip().isin(["FM-15", "FM-16", "FM-12"])].copy()
    rows = rows.sort_values("observed_at", kind="stable")
    for column, output in [("TMP", "temp_c"), ("DEW", "dewpoint_c")]:
        parts = rows[column].str.split(",", expand=True)
        value = pd.to_numeric(parts[0], errors="coerce")
        # NOAA sourced/verified codes only; missing sentinels and suspect records are excluded.
        rows[output] = value.where(parts[1].isin(["0", "1", "4", "5"]) & (value != 9999)) / 10
    good = rows.dropna(subset=["temp_c", "dewpoint_c"]).copy()
    good["timestamp_utc"] = good.observed_at.dt.floor("h")
    # Favor the latest actual observation in the hour (available only after its own timestamp).
    keep = good.drop_duplicates("timestamp_utc", keep="last").set_index("timestamp_utc")
    measured = keep[["temp_c", "dewpoint_c", "observed_at"]].reindex(HOURS)
    missing = measured.observed_at.isna()
    measured["weather_carried"] = missing
    measured = measured.ffill(limit=3)
    if measured.isna().any().any():
        raise ValueError(f"Weather coverage gap exceeds 3 hours for station {station}")
    return measured, {"source_rows_in_year": len(rows), "quality_accepted_rows": len(good),
                      "carry_forward_hours": int(missing.sum())}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--profiles", type=int, default=100)
    parser.add_argument("--output", type=Path, default=DATA / "processed")
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--fetch-only", action="store_true",
                        help="Prepare the cohort and verified raw cache for a scale benchmark.")
    parser.add_argument("--offline", action="store_true", help="Only use cached source files.")
    args = parser.parse_args()
    out, raw = args.output, DATA / "raw"
    if out.resolve() == (DATA / "processed").resolve() and args.profiles != 100:
        parser.error("Use --output for alternate cohort sizes to preserve the reference study.")
    out.mkdir(parents=True, exist_ok=True)
    meta = raw / "resstock" / METADATA
    meta_url = f"{RELEASE}/metadata_and_annual_results/by_state/state=NY/parquet/{METADATA}"
    manifest = [source(meta_url, meta, args.offline)]
    selected, eligible = cohort(meta, args.profiles)
    tasks = list(profile_sources(raw, selected)) + list(context_sources(raw))
    with ThreadPoolExecutor(max_workers=args.workers) as executor:
        manifest.extend(executor.map(lambda pair: source(*pair, args.offline), tasks))
    pinned_files = [DATA / "processed/source_manifest.csv", out / "source_manifest.csv"]
    for pinned in set(pinned_files):
        if pinned.exists():
            checks = pd.read_csv(pinned).set_index("path").sha256
            for row in manifest:
                if row["path"] in checks and row["sha256"] != checks[row["path"]]:
                    raise ValueError(f"Source checksum changed for {row['path']}")
    print(f"Verified {len(manifest)} source objects.", flush=True)
    selected.to_csv(out / "cohort.csv", index=False)
    pd.DataFrame(manifest).to_csv(out / "source_manifest.csv", index=False)
    if args.fetch_only:
        return
    parts, audits = [], []
    for (_, path), household_id in zip(profile_sources(raw, selected), selected.household_id):
        table, audit = hourly_household(path, household_id)
        parts.append(table)
        audits.append(audit)
    households = pd.concat(parts, ignore_index=True)
    households.to_parquet(out / "households.parquet", index=False, compression="zstd")
    context = pd.concat([market_series(raw, market) for market in MARKETS], axis=1)
    context.index.name = "timestamp_utc"
    weather_audit = {}
    for label, station in STATIONS.items():
        weather, stats = observed_weather(raw, station)
        if label != "lga":
            weather = weather.rename(columns=lambda c: f"{c}_jfk" if c not in ["temp_c", "dewpoint_c"]
                                     else c.replace("_c", "_jfk_c"))
        context = context.join(weather, validate="one_to_one")
        weather_audit[label] = stats
    context.insert(0, "interval_end_utc", HOURS + pd.Timedelta(hours=1))
    context["duration_minutes"] = 60
    local = HOURS.tz_convert(TZ)
    context["delivery_date"] = local.strftime("%Y-%m-%d")
    context["local_hour"] = local.hour
    context["utc_offset"] = local.strftime("%z")
    context.reset_index().to_parquet(out / "context.parquet", index=False, compression="zstd")
    # Materialize the actual many-to-one join in locally partitioned Parquet for SQL/Spark.
    panel = households.merge(context.reset_index(), on="timestamp_utc", validate="many_to_one")
    month = panel.timestamp_utc.dt.tz_convert(TZ).dt.month
    for number, subset in panel.groupby(month, sort=True):
        partition = out / "panel" / "source=nyc_hourly" / "year=2018" / f"month={number:02d}"
        partition.mkdir(parents=True, exist_ok=True)
        subset.to_parquet(partition / "part-0.parquet", index=False, compression="zstd")
    audit = {"release": "ResStock 2024 release 2, AMY 2018, upgrade 0", "eligible_occupied_nyc": eligible,
             "profiles": len(selected), "source_quarter_hours": len(households) * 4,
             "household_hours": len(households), "context_hours": len(context),
             "negative_da_hours": int(context.da_usd_mwh.lt(0).sum()),
             "negative_rt_hours": int(context.rt_usd_mwh.lt(0).sum()),
             "baseline_kwh": float(households.baseline_kwh.sum()),
             "eligible_kwh": float(households.flexible_kwh.sum()),
             "aggregation_difference_kwh": float(households.baseline_kwh.sum() - sum(a["raw_kwh"] for a in audits)),
             "rounding_clamps": sum(a["clamp_count"] for a in audits),
             "missing_household_hours": 0, "missing_market_hours": 0,
             "local_day_lengths": {str(k): int(v) for k,v in context.groupby("delivery_date").size().value_counts().items()},
             "cohort_counties": selected.county.value_counts().to_dict(), "stations": weather_audit,
             "utc_first_start": HOURS[0].isoformat(), "utc_last_end": (HOURS[-1]+pd.Timedelta(hours=1)).isoformat()}
    (out / "quality.json").write_text(json.dumps(audit, indent=2) + "\n")
    print(json.dumps(audit, indent=2))


if __name__ == "__main__":
    main()
