"""Rebuild the compact May calibration inputs from the pinned ResStock annual cache."""
import hashlib
import json

import numpy as np
import pandas as pd

from src.citywide_inputs import CACHE, INPUT, RAW
from src.ingest import DATA, HOURS, METADATA, TZ


def main():
    out = DATA / "thermal"
    ids = pd.Index(pd.read_csv(INPUT / "cohort.csv").household_id, name="household_id")
    manifest = json.loads((INPUT / "manifest.json").read_text())
    source = RAW / METADATA
    with source.open("rb") as file:
        if hashlib.file_digest(file, "sha256").hexdigest() != manifest["metadata_sha256"]:
            raise ValueError("ResStock metadata differs from the pinned NYC release")
    fields = ["in.sqft", "in.vintage", "in.geometry_building_type_recs", "in.geometry_wall_type",
              "in.hvac_cooling_type", "in.hvac_cooling_efficiency", "in.cooling_setpoint", "in.heating_setpoint"]
    meta = pd.read_parquet(source, columns=fields).loc[ids].rename_axis("household_id")
    if meta.isna().any().any() or not meta.index.is_unique:
        raise ValueError("Incomplete dwelling metadata")

    archive = pd.read_parquet(DATA / "weather/day_ahead.parquet").set_index("timestamp_utc")
    if not (archive.assumed_available_utc < archive.decision_utc).all():
        raise ValueError("May weather contrasts require an issued pre-purchase forecast")
    weather = archive.forecast_temp_c
    pd.testing.assert_index_equal(weather.index, HOURS, check_exact=True)
    may = HOURS.tz_convert(TZ).month == 5
    temp = weather.to_numpy()[may]
    hours = HOURS[may].tz_convert(TZ).hour
    # Within each local hour compare hot and mild days. Weight each matched hour equally.
    contrasts = []
    for hour in range(24):
        hot = (hours == hour) & (temp >= 23)
        mild = (hours == hour) & (temp >= 16) & (temp <= 20)
        if hot.any() and mild.any():
            contrasts.append(hot / hot.sum() - mild / mild.sum())
    if not contrasts:
        raise ValueError("May contains no matched hot/mild hours")
    weights = np.mean(contrasts, axis=0)
    hashes = pd.read_parquet(INPUT / "source_manifest.parquet").set_index("household_id").hourly_wh_sha256
    rows = []
    for household in ids:
        with np.load(CACHE / f"{household}.npz", allow_pickle=False) as archive:
            values = archive["values"]
        if hashlib.sha256(values.astype("<u4").tobytes()).hexdigest() != hashes.at[household]:
            raise ValueError(f"Changed hourly ResStock profile for {household}")
        kw = values[0, may] / 1000.0
        rows.append((kw @ weights, kw.mean()))
    stats = pd.DataFrame(rows, index=ids, columns=["may_hot_mild_kw", "may_mean_kw"])
    meta.to_parquet(out / "dwelling_metadata.parquet", compression="zstd")
    stats.to_parquet(out / "may_load_weather_contrast.parquet", compression="zstd")
    print(f"Packaged {len(ids):,} dwellings over {sum(may)} May hours with {len(contrasts)} matched clock hours.")


if __name__ == "__main__":
    main()
