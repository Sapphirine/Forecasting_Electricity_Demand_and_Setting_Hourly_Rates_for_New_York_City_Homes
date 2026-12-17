"""Build the November 2026 extension without touching original files or scoring.

Run from the EECS project with PYTHONPATH=. and the project Python environment.
"""

import datetime as dt
import hashlib
import json
import tempfile
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pandas as pd

from src import (
    operator_forecast as op,
)
from src import (
    upgrade_weather as wx,
)
from src import (
    upgrade_weather_observations as obs,
)
from src.ingest import MARKETS, NYISO, TZ
from src.multizone_archive import SLUGS, file_vintages, read_month
from src.weather_forecast import cutoff_for_date

HERE = Path("data/gcp_review")
RAW = HERE / "november"
OUT = Path("build/gcp_review/work/data")
OCT_OP = HERE / "history/20261001isolf_csv.zip"
OLD_OBS = HERE / "history/LGA_observed_2026.csv"
START, STOP = dt.date(2026, 11, 1), dt.date(2026, 12, 1)
DAY = dt.timedelta(days=1)
HOUR = pd.Timedelta(hours=1)
HOURS = (
    pd.date_range(START, STOP, freq="h", inclusive="left", tz=TZ, name="timestamp_utc")
    .tz_convert("UTC")
    .as_unit("ns")
)
FORECAST = Path("forecast_upgrade")
MULTI = Path("multizone_nyiso/nyiso_11zone_hourly.parquet")
RECEIPT = {}


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def append(path, new):
    """Check overlap and exact historical equality. Re-read after serialization."""
    old = pd.read_parquet(Path("data") / path)
    if path == MULTI:
        old = old.set_index("timestamp_utc")
    pd.testing.assert_index_equal(new.index, HOURS)
    assert new.columns.tolist() == old.columns.tolist()
    assert not new.isna().any().any(), f"Missing new measurements in {path}"
    assert old.index[-1] + HOUR == HOURS[0]
    combined = pd.concat([old, new.astype(old.dtypes)])
    assert combined.index.is_monotonic_increasing and combined.index.is_unique
    target = OUT / path
    target.parent.mkdir(parents=True, exist_ok=True)
    if path == MULTI:
        combined.reset_index().to_parquet(target, index=False, compression="zstd")
        read = pd.read_parquet(target).set_index("timestamp_utc")
    else:
        wx.write_table(combined, target)
        read = pd.read_parquet(target)
    pd.testing.assert_frame_equal(
        read[: len(old)], old, check_exact=True, check_freq=False
    )
    pd.testing.assert_frame_equal(
        read[len(old) :], new.astype(old.dtypes), check_exact=True, check_freq=False
    )
    RECEIPT[str(path)] = dict(
        previous_rows=len(old),
        added_rows=len(new),
        rows=len(read),
        previous_sha256=sha(Path("data") / path),
        sha256=sha(target),
        added_missing_cells=int(new.isna().sum().sum()),
    )
    return read


def operator():
    arrays = {}
    with patch.multiple(op, START=START, STOP=STOP - DAY, source=lambda *_: {}):
        for m, location in [(10, OCT_OP.parent), (11, RAW)]:
            with patch.object(op, "CACHE", location):
                arrays.update(op.archive(dt.date(2026, m, 1), True)[1])
    frames = []
    for target in pd.date_range(START, STOP, inclusive="left").date:
        hours = HOURS[HOURS.tz_convert(TZ).date == target]
        cutoff = cutoff_for_date(target)
        f = pd.DataFrame(index=hours)
        for lead_min, prefix in [(1, "operator"), (2, "older")]:
            for lead in range(lead_min, 6):
                issued = target - lead * DAY
                ent = arrays.get((target, issued))
                if ent is not None and ent[1] < cutoff:
                    f[prefix + "_mw"] = ent[0]
                    f[prefix + "_file_date"] = issued.isoformat()
                    f[prefix + "_available_utc"] = ent[1]
                    break
            else:
                raise RuntimeError(f"Missing eligible {prefix} on {target}")
        frames.append(f)
    return pd.concat(frames)


def stations():
    with patch.multiple(
        wx,
        weather_spec=lambda station, year: ("", RAW / f"{station}.csv"),
        hours_for_year=lambda year: HOURS,
    ):
        new = wx.both_stations(2026)
    assert (new.cycle_utc + 6 * HOUR < new.decision_utc).all()
    assert (new.jfk_cycle_utc + 6 * HOUR < new.decision_utc).all()
    return new


def reports(airports):
    # Include a portion of October to allow complete 72-hour weather summaries on Nov 1.
    with tempfile.TemporaryDirectory(dir=OUT.parent) as tmp:
        tmp = Path(tmp)
        wx.write_table(airports, tmp / "airports.parquet")
        octobs = pd.read_csv(OLD_OBS)
        octobs = octobs[(octobs.valid >= "2026-10-01") & (octobs.valid < "2026-10-25")]
        rep = pd.concat(
            [octobs, pd.read_csv(RAW / "LGA_observed.csv")], ignore_index=True
        )
        path = tmp / "reports.csv"
        rep.to_csv(path, index=False)
        with patch.multiple(
            obs,
            YEARS=[2026],
            hours_for_year=lambda year: HOURS,
            observation_specs=lambda: [("", path)],
            INPUT=tmp,
        ):
            obs.build_observations()
        return pd.read_parquet(tmp / "asof_observations.parquet")


def markets():
    series = []
    paths = {}
    for product, (suffix, *_) in MARKETS.items():
        name = f"20261101{product}{suffix}_csv.zip"
        path = paths[product] = RAW / name
        series.append(wx.monthly_product((f"{NYISO}/{product}/{name}", path)))
    market = pd.concat(series, axis=1).rename_axis("timestamp_utc")
    assert not market.isna().any().any()
    pd.testing.assert_index_equal(market.index, HOURS)
    market["rt_price_from_dispatch"] = False
    panel = pd.concat(
        [
            read_month(paths["damlbmp" if k == "da" else "rtlbmp"], k)
            for k in ("da", "rt")
        ],
        axis=1,
    ).rename_axis("timestamp_utc")
    pd.testing.assert_index_equal(panel.index, HOURS)
    for slug in SLUGS:
        panel["sp_" + slug] = panel["rt_" + slug] - panel["da_" + slug]
        panel["mcc_" + slug] = panel["da_mcc_" + slug]
    for k in ("da", "rt"):
        np.testing.assert_allclose(
            panel[k + "_nyc"], market[k + "_usd_mwh"], rtol=0, atol=1e-6
        )
    panel = panel.astype("float32")
    days = pd.Series(HOURS.tz_convert(TZ).date, index=HOURS)
    for k, src in [("da", "damlbmp"), ("rt", "rtlbmp"), ("load", "palIntegrated")]:
        panel[k + "_file_available_utc"] = pd.to_datetime(
            days.map(file_vintages(paths[src])), utc=True
        )
    panel["spread_label_available_utc"] = pd.concat(
        [
            panel.da_file_available_utc,
            panel.rt_file_available_utc,
            pd.Series(HOURS + HOUR, index=HOURS),
        ],
        axis=1,
    ).max(axis=1)
    assert not panel.isna().any().any()
    return market, panel


def main():
    assert len(HOURS) == 721 and len(np.unique(HOURS.tz_convert(TZ).date)) == 30
    assert (HOURS.tz_convert(TZ).hour == 1).sum() == 31
    for s in json.loads((HERE / "sources.json").read_text()):
        assert sha(RAW / s["name"]) == s["sha256"]
    airport = stations()
    all_airports = append(FORECAST / "airports.parquet", airport)
    historical = reports(all_airports)
    assert (historical.last_observation_utc + HOUR < airport.decision_utc).all()
    assert (historical.decision_utc == airport.decision_utc).all()
    append(FORECAST / "asof_observations.parquet", historical)
    reference = operator()
    assert (reference.operator_available_utc < airport.decision_utc).all()
    append(FORECAST / "operator.parquet", reference)
    market, panel = markets()
    append(FORECAST / "context.parquet", airport.join(market, validate="one_to_one"))
    append(MULTI, panel)
    manifest = dict(
        first_hour_utc=HOURS[0].isoformat(),
        last_hour_utc=HOURS[-1].isoformat(),
        hours=len(HOURS),
        days=30,
        timezone=TZ,
        extra_fall_hour=True,
        checks=[
            "All historical rows unchanged",
            "Strict pre-purchase release for both airports, observations and P7",
            "No missing market hours",
            "Both daylight-saving 01:00 intervals retained",
            "11-zone and single-zone prices agree",
        ],
        caveat="NYISO ZIP modification timestamps interpreted as fixed EST proxy release times. P7 adds 12 h. MOS issue + 6 h. METAR observations end at least one hour before purchase. No scores computed here.",
        local_inputs={str(p): sha(p) for p in [OCT_OP, OLD_OBS]},
        files=RECEIPT,
    )
    (OUT.parent / "coverage.json").write_text(json.dumps(manifest, indent=2) + "\n")
    print("Verified overlays", list(RECEIPT))


if __name__ == "__main__":
    main()
