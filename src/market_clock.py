"""Replay publication proxies for Zone J. Filenames denote first delivery, not issuance.

Raw ZIP timestamps have no timezone flag. Use New York civil time for P-7, also
score the fixed-EST plus 12 h convention used in the December archive. Do not
use a later, more accurate P-7 in a morning purchase. File times can be revisions.
"""

from datetime import datetime
from hashlib import sha256
import argparse
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from zipfile import ZipFile

import numpy as np
import pandas as pd

from .multizone_archive import ZONES
from .weather_forecast import TZ, cutoff_for_date

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
OUT = ROOT / "outputs/validation"
DAY = pd.Timedelta(days=1)


def local_gate(day, hour):
    return (
        (pd.Timestamp(day) - DAY + pd.Timedelta(hours=hour))
        .tz_localize(TZ)
        .tz_convert("UTC")
    )


def latest_before(entries, gate):
    """Each entry is (first delivery date, release proxy, vector). Exclude equality."""
    eligible = [e for e in entries if e[1] < gate]
    return max(eligible, key=lambda e: (e[0], e[1])) if eligible else None


def paths(start="2022-01-01", stop="2026-11-30"):
    since = (pd.Timestamp(start) - DAY * 6).strftime("%Y%m")
    through = pd.Timestamp(stop).strftime("%Y%m")
    manifest = pd.read_csv(DATA / "forecast_upgrade/operator_sources.csv")
    for row in manifest.itertuples():
        if since <= Path(row.path).name[:6] <= through:
            yield DATA / row.path, row.sha256
    for job in json.loads((DATA / "gcp_review/sources.json").read_text()):
        if "isolf" in job["name"] and since <= Path(job["name"]).name[:6] <= through:
            yield DATA / "gcp_review/november" / job["name"], job["sha256"]


def extract(start="2022-01-01", stop="2026-11-30"):
    """Read physical hours in file order. Both November folds must survive."""
    records = {}
    start, stop = pd.Timestamp(start), pd.Timestamp(stop)
    for path, digest in paths(start, stop):
        if sha256(path.read_bytes()).hexdigest() != digest:
            raise ValueError(f"Changed P-7 bytes in {path.name}")
        with ZipFile(path) as z:
            for item in z.infolist():
                if not item.filename.endswith("isolf.csv"):
                    continue
                first = pd.to_datetime(Path(item.filename).name[:8], format="%Y%m%d")
                wall = pd.Timestamp(datetime(*item.date_time))
                stamp = wall.tz_localize(TZ).tz_convert("UTC")
                delayed = wall.tz_localize("Etc/GMT+5").tz_convert(
                    "UTC"
                ) + pd.Timedelta(hours=12)
                with z.open(item) as f:
                    frame = pd.read_csv(f, usecols=["Time Stamp", "N.Y.C."])
                times = pd.to_datetime(frame["Time Stamp"], format="%m/%d/%Y %H:%M")
                if times.iloc[0].normalize() != first:
                    raise ValueError(
                        f"P-7 file day disagrees with first target {item.filename}"
                    )
                for day, part in frame.groupby(times.dt.normalize()):
                    if not start <= day <= stop:
                        continue
                    index = pd.date_range(
                        day.tz_localize(TZ),
                        (day + DAY).tz_localize(TZ),
                        freq="h",
                        inclusive="left",
                    )
                    if not index.tz_localize(None).equals(
                        pd.DatetimeIndex(times.loc[part.index])
                    ):
                        continue
                    mw = part["N.Y.C."].to_numpy(float)
                    if not np.all((mw > 0) & (mw < 40000)):
                        continue
                    if first in records.setdefault(day, {}):
                        raise ValueError(f"Duplicate member for {first}, {day}")
                    records[day][first] = (stamp, delayed, mw)
    return records


def audit(ledger, records):
    rows = []
    for day, part in ledger.groupby(
        ledger.index.tz_convert(TZ).tz_localize(None).normalize()
    ):
        cutoff = cutoff_for_date(day)
        firsts = records[day]
        entries = [(k, v[0], v[2]) for k, v in firsts.items()]
        delayed = [(k, v[1], v[2]) for k, v in firsts.items() if k < day]
        if not part.decision_utc.eq(cutoff).all():
            raise ValueError(f"Wrong order clock for {day}")
        table = part[
            ["zone_load_mw", "decision_utc", "operator_mw", "neural_combined", "blend"]
        ].copy()
        for name, hour in (
            ("early", 4),
            ("close", 5),
            ("later", 8.25),
            ("post", 16),
            ("buffered", 4),
        ):
            first, release, values = latest_before(
                delayed if name == "buffered" else entries, local_gate(day, hour)
            )
            table[name + "_mw"] = values
            table[name + "_file"] = first
            table[name + "_release"] = release
            table[name + "_lead"] = (day - first).days
        stamp, _, target = firsts[day]
        table["first_target_mw"] = target
        table["first_target_release"] = stamp
        table["delivery"] = day
        np.testing.assert_allclose(
            table.buffered_mw, part.operator_mw, rtol=0, atol=1e-5
        )
        if not table.buffered_release.eq(part.operator_available_utc).all():
            raise ValueError(f"Buffered publication time differs on {day}")
        rows.append(table)
    result = pd.concat(rows)
    pd.testing.assert_index_equal(result.index, ledger.index)
    return result


def score(result):
    rows = []
    for period, frame in (
        ("2022-Oct26", result[result.delivery < "2026-11-01"]),
        ("Nov26", result[result.delivery >= "2026-11-01"]),
        ("Jan-Oct26", result[result.delivery.between("2026-01-01", "2026-10-31")]),
    ):
        for method in [
            "buffered_mw",
            "early_mw",
            "close_mw",
            "later_mw",
            "post_mw",
            "first_target_mw",
            "neural_combined",
            "blend",
        ]:
            prefix = method.removesuffix("_mw")
            available = (
                frame[prefix + "_release"]
                if prefix + "_release" in frame
                else frame.decision_utc
            )
            lead = frame.get(prefix + "_lead")
            error = frame[method] - frame.zone_load_mw
            rows.append(
                dict(
                    window=period,
                    method=method,
                    hours=len(frame),
                    days=frame.delivery.nunique(),
                    mae_mw=error.abs().mean(),
                    rmse_mw=np.sqrt((error**2).mean()),
                    target_file_days=(
                        frame.loc[lead == 0, "delivery"].nunique()
                        if lead is not None
                        else frame.delivery.nunique()
                        if prefix == "first_target"
                        else None
                    ),
                    archived_after_order_days=(
                        frame.loc[available >= frame.decision_utc, "delivery"].nunique()
                        if method.endswith("_mw")
                        else None
                    ),
                )
            )
    return pd.DataFrame(rows)


def market_2018():
    """Rebuild the NYCA coincident hour from the same 11 load zones, excluding duplicate aggregate rows."""
    frames = []
    manifest = pd.read_csv(DATA / "processed/source_manifest.csv").set_index("path")
    for month in range(1, 13):
        name = f"raw/nyiso/2018{month:02}01palIntegrated_csv.zip"
        path = DATA / name
        if sha256(path.read_bytes()).hexdigest() != manifest.at[name, "sha256"]:
            raise ValueError(f"Changed integrated load file {name}")
        with ZipFile(path) as z:
            for item in z.namelist():
                if item.endswith(".csv"):
                    with z.open(item) as f:
                        frames.append(pd.read_csv(f))
    s = pd.concat(frames, ignore_index=True)
    s = s[s.Name.isin(ZONES)]
    utc = pd.to_datetime(s["Time Stamp"], format="%m/%d/%Y %H:%M:%S") + pd.to_timedelta(
        s["Time Zone"].map({"EDT": 4, "EST": 5}), unit="h"
    )
    loads = s.assign(timestamp_utc=utc.dt.tz_localize("UTC")).pivot(
        index="timestamp_utc", columns="Name", values="Integrated Load"
    )
    prices = pd.read_parquet(
        DATA / "multizone_nyiso/nyiso_11zone_hourly.parquet"
    ).set_index("timestamp_utc")
    ctx = pd.read_parquet(DATA / "processed/context.parquet").set_index("timestamp_utc")
    pd.testing.assert_index_equal(loads.index, ctx.index)
    if loads.shape != (8760, 11) or loads.isna().any().any():
        raise ValueError("Expected 11 complete zones")
    np.testing.assert_allclose(loads["N.Y.C."], ctx.zone_load_mw, rtol=1e-6)
    prices = prices.reindex(ctx.index)
    np.testing.assert_allclose(prices.da_nyc, ctx.da_usd_mwh, rtol=1e-6)
    np.testing.assert_allclose(prices.rt_nyc, ctx.rt_usd_mwh, rtol=1e-6)
    out = pd.DataFrame(
        dict(
            nyca_mw=loads.sum(axis=1),
            zone_j_mw=loads["N.Y.C."],
            da_release=prices.da_file_available_utc,
            rt_release=prices.rt_file_available_utc,
        )
    )
    local = out.index.tz_convert(TZ).tz_localize(None).normalize()
    out["decision"] = (local - pd.Timedelta(hours=20)).tz_localize(TZ).tz_convert("UTC")
    out["post"] = (local - pd.Timedelta(hours=8)).tz_localize(TZ).tz_convert("UTC")
    if not (
        (out.da_release > out.decision)
        & (out.da_release < out.post)
        & (out.rt_release > out.post)
    ).all():
        raise ValueError("Day-ahead publication proxy fails purchase/post gates")
    return out


def historical_day(day, saved, available):
    """Audit the long operator panel without treating an archive time as a live feed."""
    d = pd.Timestamp(day)
    gate = local_gate(d, 4)
    expected = pd.date_range(
        d.tz_localize(TZ), (d + DAY).tz_localize(TZ), freq="h", inclusive="left"
    ).tz_convert("UTC")
    if not saved.index.equals(expected):
        raise ValueError(f"Unmatched P-7 delivery hours on {d.date()}")
    same, _, _ = available[d]
    civil = [(first, stamp, values) for first, (stamp, _, values) in available.items()]
    row = dict(
        delivery=d.date().isoformat(),
        hours=len(saved),
        purchase_utc=gate.isoformat(),
        first_target_utc=same.isoformat(),
        first_target_before_gate=same < gate,
    )
    for label, hour in (("early", 4), ("close", 5)):
        selected = latest_before(civil, local_gate(d, hour))
        if selected is None:
            raise ValueError(f"No {label} P-7 file on {d.date()}")
        first, stamp, values = selected
        row[label + "_file"] = first.date().isoformat()
        row[label + "_utc"] = stamp.isoformat()
        row[label + "_lead_days"] = (d - first).days
        row[label + "_mismatched_hours"] = int(
            np.count_nonzero(values != saved.operator_mw)
        )
    for label, minimum in (("operator", 1), ("older", 2)):
        candidates = [
            (first, delay, mw)
            for first, (_, delay, mw) in available.items()
            if minimum <= (d - first).days <= 5
        ]
        selected = latest_before(candidates, gate)
        if selected is None:
            raise ValueError(f"No {label} buffered P-7 file on {d.date()}")
        first, stamp, values = selected
        date_label = first.date().isoformat()
        if (
            not saved[label + "_file_date"].eq(date_label).all()
            or not saved[label + "_available_utc"].eq(stamp).all()
        ):
            raise ValueError(f"Wrong {label} P-7 source or clock on {d.date()}")
        np.testing.assert_array_equal(values, saved[label + "_mw"].to_numpy())
        row[label + "_file"] = date_label
        row[label + "_utc"] = stamp.isoformat()
        row[label + "_lead_days"] = (d - first).days
    return row


def history(out):
    start, stop = "2014-01-01", "2026-10-31"
    records = extract(start, stop)
    saved = pd.read_parquet(DATA / "forecast_upgrade/operator.parquet")
    days = pd.date_range(start, stop, freq="D")
    if not days.equals(pd.DatetimeIndex(sorted(records))):
        raise ValueError("Incomplete P-7 archive for the long Zone J study")
    dates = saved.index.tz_convert(TZ).tz_localize(None).normalize()
    rows = [
        historical_day(day, part, records[day]) for day, part in saved.groupby(dates)
    ]
    frame = pd.DataFrame(rows)
    if not days.equals(pd.DatetimeIndex(frame.delivery)):
        raise ValueError("Incomplete P-7 operator panel")
    report = (
        frame.assign(
            year=frame.delivery.str[:4],
            older_same=frame.operator_file == frame.older_file,
            early_diff=frame.early_file != frame.operator_file,
            close_diff=frame.early_file != frame.close_file,
            lead1=frame.early_lead_days == 1,
            lead2=frame.early_lead_days == 2,
        )
        .groupby("year", as_index=False)
        .agg(
            days=("delivery", "size"),
            hours=("hours", "sum"),
            lead1_days=("lead1", "sum"),
            lead2_days=("lead2", "sum"),
            older_same_days=("older_same", "sum"),
            first_target_before_gate_days=("first_target_before_gate", "sum"),
            distinct_close_days=("close_diff", "sum"),
            distinct_buffered_days=("early_diff", "sum"),
            early_mismatched_hours=("early_mismatched_hours", "sum"),
            close_mismatched_hours=("close_mismatched_hours", "sum"),
        )
    )
    out.mkdir(exist_ok=True, parents=True)
    frame.to_csv(out / "operator_history_days.csv", index=False)
    report.to_csv(out / "operator_history.csv", index=False)
    print(
        f"Verified the full P-7 purchase history, {len(frame):,} dates and {len(saved):,} hours."
    )
    print(report.to_string(index=False))


def run(out):
    ledger = pd.read_parquet(
        ROOT / "outputs/gcp_review/forecasts/ledger.parquet"
    ).query("period == 'test'")
    expected = pd.date_range(
        "2022-01-01", "2026-12-01", inclusive="left", freq="h", tz=TZ
    ).tz_convert("UTC")
    if not ledger.index.equals(expected):
        raise ValueError("Missing or duplicate test hours")
    result = audit(ledger, extract())
    scores = score(result)
    market = market_2018()
    out.mkdir(exist_ok=True, parents=True)
    result.to_parquet(out / "operator_hours.parquet", compression="zstd")
    scores.to_csv(out / "operator_scores.csv", index=False)
    market.to_parquet(out / "market_hours.parquet", compression="zstd")
    print(scores.head(16).to_string(index=False))
    print(market.loc[market[["nyca_mw", "zone_j_mw"]].idxmax()].to_string())


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=OUT)
    parser.add_argument("--check", action="store_true")
    parser.add_argument(
        "--history",
        action="store_true",
        help="Audit the full 2014 through October 2026 panel in the full edition",
    )
    args = parser.parse_args()
    action = history if args.history else run
    tables = (
        ("operator_history_days.csv", "operator_history.csv")
        if args.history
        else ("operator_hours.parquet", "market_hours.parquet", "operator_scores.csv")
    )
    if args.check:
        with TemporaryDirectory() as tmp:
            action(Path(tmp))
            for name in tables:
                read = pd.read_csv if name.endswith(".csv") else pd.read_parquet
                pd.testing.assert_frame_equal(
                    read(Path(tmp) / name), read(args.output / name), check_exact=True
                )
    else:
        action(args.output)
