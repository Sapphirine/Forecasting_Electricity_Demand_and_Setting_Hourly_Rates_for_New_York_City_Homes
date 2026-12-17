"""Rebuild the 11-zone feature archive from the project's original NYISO hourly products."""

import io
import zipfile
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd

from src.weather_forecast import TZ

ROOT = Path(__file__).resolve().parents[1]
PANEL = ROOT / "data/multizone_nyiso/nyiso_11zone_hourly.parquet"
ZONES = [
    "WEST",
    "GENESE",
    "CENTRL",
    "NORTH",
    "MHK VL",
    "CAPITL",
    "HUD VL",
    "MILLWD",
    "DUNWOD",
    "N.Y.C.",
    "LONGIL",
]
SLUGS = [name.lower().replace(".", "").replace(" ", "_") for name in ZONES]


def read_month(path, product):
    with zipfile.ZipFile(path) as archive:
        parts = []
        for name in sorted(n for n in archive.namelist() if n.endswith(".csv")):
            with archive.open(name) as stream:
                header = stream.readline()
                if not parts:
                    parts.append(header)
                parts.append(stream.read())
    rows = pd.read_csv(io.BytesIO(b"".join(parts)))
    rows = rows[rows.Name.isin(ZONES)].copy()
    wall = pd.to_datetime(rows["Time Stamp"])
    if "Time Zone" in rows:
        offset = rows["Time Zone"].map({"EDT": 4, "EST": 5})
        if offset.isna().any():
            raise ValueError(f"Unknown UTC offset in {path}")
        rows["utc"] = (wall + pd.to_timedelta(offset, unit="h")).dt.tz_localize("UTC")
    else:
        # In an autumn archive the same wall-clock hour occurs twice for each zone.
        rows["utc"] = wall.groupby(rows.Name).transform(
            lambda zonal_wall: zonal_wall.dt.tz_localize(
                TZ, ambiguous="infer"
            ).dt.tz_convert("UTC")
        )
    fields = {
        "LBMP ($/MWHr)": product,
        "Marginal Cost Congestion ($/MWHr)": product + "_mcc",
    }
    wide = rows.pivot(index="utc", columns="Name", values=list(fields))
    return pd.concat(
        {
            f"{prefix}_{slug}": wide[(field, zone)]
            for field, prefix in fields.items()
            for zone, slug in zip(ZONES, SLUGS)
        },
        axis=1,
    )


def file_vintages(path):
    # ZIP central directory stores a timezone-naive last-modification clock.
    # Fixed EST is conservative throughout daylight-saving time and matches
    # the project's archived P-7 handling.
    with zipfile.ZipFile(path) as archive:
        return {
            pd.Timestamp(Path(entry.filename).name[:8]).date(): pd.Timestamp(
                datetime(*entry.date_time), tz="Etc/GMT+5"
            ).tz_convert("UTC")
            for entry in archive.infolist()
            if entry.filename.endswith(".csv")
        }


def rebuild():
    parts = []
    vintages = {key: {} for key in ("da", "rt", "load", "dispatch")}
    for month in pd.period_range("2017-01", "2026-10", freq="M"):
        directory = "forecast_upgrade" if month.year == 2026 else "multiyear"
        raw = ROOT / f"data/raw/{directory}/nyiso"
        if month.year == 2018:
            raw = ROOT / "data/raw/nyiso"
        for key, suffix in (
            ("da", "damlbmp_zone"),
            ("rt", "rtlbmp_zone"),
            ("load", "palIntegrated"),
        ):
            vintages[key].update(
                file_vintages(raw / f"{month.strftime('%Y%m')}01{suffix}_csv.zip")
            )
        if str(month) == "2026-07":
            vintages["dispatch"].update(
                file_vintages(raw / "20260701realtime_zone_csv.zip")
            )
        tables = [
            read_month(
                raw / f"{month.strftime('%Y%m')}01{folder}_zone_csv.zip", product
            )
            for product, folder in (("da", "damlbmp"), ("rt", "rtlbmp"))
        ]
        parts.append(pd.concat(tables, axis=1))
    panel = pd.concat(parts).sort_index()
    hours = pd.date_range(
        "2017-01-01", "2026-11-01", tz=TZ, freq="h", inclusive="left"
    ).tz_convert("UTC")
    if panel.index.has_duplicates or not panel.index.isin(hours).all():
        raise ValueError("Archive has duplicate or out-of-range UTC intervals")
    panel = panel.reindex(hours).rename_axis("timestamp_utc")
    for slug in SLUGS:
        panel["sp_" + slug] = panel["rt_" + slug] - panel["da_" + slug]
        panel["mcc_" + slug] = panel["da_mcc_" + slug]  # legacy name
    ctx = pd.read_parquet(ROOT / "data/forecast_upgrade/context.parquet").reindex(hours)
    for field in ("da", "rt"):
        values = panel[field + "_nyc"].dropna()
        np.testing.assert_allclose(
            values, ctx.loc[values.index, field + "_usd_mwh"], rtol=0, atol=0.00501
        )
    panel = panel.astype("float32")
    days = pd.Series(hours.tz_convert(TZ).date, index=panel.index)
    for key in ("da", "rt", "load"):
        panel[key + "_file_available_utc"] = pd.to_datetime(
            days.map(vintages[key]), utc=True
        )
    rt_label = panel.rt_file_available_utc.where(
        panel.rt_nyc.notna(), pd.to_datetime(days.map(vintages["dispatch"]), utc=True)
    )
    panel["spread_label_available_utc"] = pd.concat(
        [
            panel.da_file_available_utc,
            rt_label,
            pd.Series(hours + pd.Timedelta(hours=1), index=hours),
        ],
        axis=1,
    ).max(axis=1)
    if (
        rt_label.isna().any()
        or panel[["da_file_available_utc", "load_file_available_utc"]]
        .isna()
        .any()
        .any()
    ):
        raise ValueError(
            "Missing the archive vintage for a settled price or load target"
        )
    panel.reset_index().to_parquet(PANEL, index=False, compression="zstd")
    return panel


if __name__ == "__main__":
    frame = rebuild()
    print(
        f"{len(frame):,} physical UTC hours. Missing hourly RT reports: {frame.rt_nyc.isna().sum()}"
    )
