"""Replay the local event journal, checkpoint SQLite microbatches and audit late updates."""

import argparse
import json
import os
import sqlite3
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import numpy as np
import pandas as pd

if not __package__:
    from _entrypoint import direct_script_package

    __package__ = direct_script_package()

from .stream_events import epoch, prepare, unpack
from .stream_journal import (
    MAX_LINE,
    digest,
    fingerprint,
    read_record,
    validate,
    validate_prefix,
    limits,
)
from .simulate import ALLOWANCES, TZ

ROOT = Path(__file__).resolve().parents[1]
SQL = """
CREATE TABLE IF NOT EXISTS checkpoint(id INTEGER PRIMARY KEY, fingerprint TEXT, next_offset INTEGER,
    max_time INTEGER, applied INTEGER, duplicates INTEGER, stale INTEGER, late INTEGER, commits INTEGER,
    next_byte INTEGER, rejected INTEGER);
CREATE TABLE IF NOT EXISTS locations(offset INTEGER PRIMARY KEY, pos INTEGER, nbytes INTEGER, sha BLOB);
CREATE TABLE IF NOT EXISTS rejected(offset INTEGER PRIMARY KEY, reason TEXT);
CREATE TABLE IF NOT EXISTS incomplete(month TEXT,arm TEXT, missing INTEGER, PRIMARY KEY(month,arm));
CREATE TABLE IF NOT EXISTS seen(id TEXT PRIMARY KEY, digest BLOB);
CREATE TABLE IF NOT EXISTS latest(kind TEXT,arm TEXT,k TEXT,version INTEGER,PRIMARY KEY(kind,arm,k));
CREATE TABLE IF NOT EXISTS plan(h INTEGER,arm TEXT,date TEXT,month TEXT,q REAL,rate REAL,da REAL,
    cutoff INTEGER,posted INTEGER,cycle INTEGER,available INTEGER,PRIMARY KEY(h,arm));
CREATE TABLE IF NOT EXISTS rt(h INTEGER PRIMARY KEY,price REAL);
CREATE TABLE IF NOT EXISTS meter(h INTEGER,arm TEXT,offset INTEGER,kwh REAL,PRIMARY KEY(h,arm));
CREATE TABLE IF NOT EXISTS fact(h INTEGER,arm TEXT,month TEXT,kwh REAL,cost REAL,
    PRIMARY KEY(h,arm));
CREATE INDEX IF NOT EXISTS month_facts ON fact(month,arm);
CREATE TABLE IF NOT EXISTS dirty(month TEXT,arm TEXT,PRIMARY KEY(month,arm));
CREATE TABLE IF NOT EXISTS monthly(month TEXT,arm TEXT,allowance REAL,version INTEGER,cost REAL,
    gross REAL,reference REAL,rebate REAL,net REAL,margin REAL,recipients INTEGER,
    PRIMARY KEY(month,arm,allowance));
CREATE TABLE IF NOT EXISTS customers(month TEXT,arm TEXT,allowance REAL,version INTEGER,customer INTEGER,
    gross REAL,reference REAL,rebate REAL,net REAL,PRIMARY KEY(month,arm,allowance,version,customer));
CREATE TABLE IF NOT EXISTS postings(month TEXT,arm TEXT,version INTEGER,allowance REAL,watermark INTEGER,
    cost REAL,gross REAL,rebate REAL,margin REAL,PRIMARY KEY(month,arm,version,allowance));
CREATE TABLE IF NOT EXISTS trace(offset INTEGER,tag TEXT,kind TEXT,arm TEXT,revision INTEGER,
    event_time INTEGER,arrival INTEGER,watermark_before INTEGER,status TEXT,behind_watermark INTEGER);
"""


def initialize(db, journal, config):
    key = fingerprint(journal, config)
    db.executescript(SQL)
    fresh = db.execute("INSERT OR IGNORE INTO checkpoint VALUES(1,?,0,0,0,0,0,0,0,0,0)", (key,))
    if fresh.rowcount:
        months = pd.period_range(config["start"],config["end"],freq="M")
        db.executemany("INSERT INTO dirty VALUES(?,?)",
                       ((str(m),arm) for m in months for arm in config["arms"]))
    if db.execute("SELECT fingerprint FROM checkpoint").fetchone()[0] != key:
        raise ValueError("Incompatible journal, config or checkpoint schema")
    db.commit()


def recalculate(db, h, arm):
    row = db.execute(
        """SELECT p.month,p.q,p.da,r.price,m.kwh FROM plan p
        JOIN rt r ON r.h=p.h JOIN meter m ON m.h=p.h AND m.arm=p.arm
        WHERE p.h=? AND p.arm=? AND p.q IS NOT NULL AND p.rate IS NOT NULL""",
        (h, arm),
    ).fetchone()
    if not row:
        return
    month, q, da, rt, actual = row
    cost = (q * da + (actual - q) * rt) / 1000.0
    db.execute(
        "INSERT OR REPLACE INTO fact VALUES(?,?,?,?,?)", (h, arm, month, actual, cost)
    )
    db.execute("INSERT OR IGNORE INTO dirty VALUES(?,?)", (month, arm))


def apply_event(db, e, config, offset):
    body, arm, key = e["body"], e["arm"], e["key"]
    kind = e["kind"]
    if kind == "purchase":
        for h, q in zip(body["hours"], body["q"], strict=True):
            db.execute(
                """INSERT INTO plan(h,arm,date,month,q,cutoff,cycle,available) VALUES(?,?,?,?,?,?,?,?)
                ON CONFLICT(h,arm) DO UPDATE SET q=excluded.q,cutoff=excluded.cutoff,
                cycle=excluded.cycle,available=excluded.available""",
                (h, arm, key, key[:7], q, e["at"], body["cycle"], body["available"]),
            )
            recalculate(db, h, arm)
    elif kind == "tariff":
        for h, da, rate in zip(body["hours"], body["da"], body["rates"], strict=True):
            db.execute(
                """INSERT INTO plan(h,arm,date,month,rate,da,posted) VALUES(?,?,?,?,?,?,?)
                ON CONFLICT(h,arm) DO UPDATE SET rate=excluded.rate,da=excluded.da,posted=excluded.posted""",
                (h, arm, key, key[:7], rate, da, e["at"]),
            )
            recalculate(db, h, arm)
    elif kind == "rt_price":
        db.execute("INSERT OR REPLACE INTO rt VALUES(?,?)", (key, body["price"]))
        for selected in config["arms"]:
            recalculate(db, key, selected)
    elif kind == "meter":
        # A byte pointer retains access to the full revision in the input log.
        # Only its scalar sum is needed for hourly settlement in either price arm.
        kwh = float(unpack(body["load"]).sum())
        db.execute(
            "INSERT OR REPLACE INTO meter VALUES(?,?,?,?)", (key, arm, offset, kwh)
        )
        recalculate(db, key, arm)


def close_windows(db, config, watermark, reader):
    for month, arm in db.execute(
        "SELECT month,arm FROM dirty ORDER BY month,arm"
    ).fetchall():
        start = pd.Timestamp(month + "-01", tz=TZ)
        end = start + pd.offsets.MonthBegin()
        if epoch(end) > watermark:
            continue
        expected = (epoch(end) - epoch(start)) // 3600
        count = db.execute(
            "SELECT count(*) FROM fact WHERE month=? AND arm=?", (month, arm)
        ).fetchone()[0]
        db.execute("DELETE FROM dirty WHERE month=? AND arm=?", (month, arm))
        if count != expected:
            db.execute(
                "INSERT OR REPLACE INTO incomplete VALUES(?,?,?)",
                (month, arm, expected - count),
            )
            continue
        db.execute("DELETE FROM incomplete WHERE month=? AND arm=?", (month, arm))
        # At most one decoded household vector plus two running sums. A late
        # revision re-reads only that arm/month from the indexed event log.
        gross, reference = np.zeros((2, len(config["ids"])))
        cost = 0.0
        records = db.execute(
            """SELECT f.h,f.cost,p.rate,l.pos,l.nbytes,l.sha
                  FROM fact f JOIN plan p USING(h,arm) JOIN meter m USING(h,arm)
                  JOIN locations l ON l.offset=m.offset WHERE f.month=? AND f.arm=? ORDER BY f.h""",
            (month, arm),
        )
        for i, (stamp, price, rate, pos, n, sha) in enumerate(records):
            if stamp != epoch(start) + i * 3600:
                raise ValueError("Missing or duplicated calendar interval")
            event = json.loads(read_record(reader, pos, n, sha))
            if event["key"] != stamp or event["arm"] != arm:
                raise ValueError("Meter pointer/key mismatch")
            cost += price
            gross += unpack(event["body"]["load"]) * rate
            reference += unpack(event["body"]["base"]) * config["flat"]
        if stamp != epoch(end) - 3600:
            raise ValueError("Incomplete billing join")
        version = db.execute(
            "SELECT coalesce(max(version),0)+1 FROM monthly WHERE month=? AND arm=?",
            (month, arm),
        ).fetchone()[0]
        for allowance in ALLOWANCES:
            rebate = np.maximum(gross - (1 + allowance) * reference, 0.0)
            net = gross - rebate
            margin = float(net.sum() - cost)
            db.execute(
                "INSERT OR REPLACE INTO monthly VALUES(?,?,?,?,?,?,?,?,?,?,?)",
                (
                    month,
                    arm,
                    allowance,
                    version,
                    cost,
                    float(gross.sum()),
                    float(reference.sum()),
                    float(rebate.sum()),
                    float(net.sum()),
                    margin,
                    int((rebate > 1e-8).sum()),
                ),
            )
            db.executemany(
                "INSERT INTO customers VALUES(?,?,?,?,?,?,?,?,?)",
                (
                    (
                        month,
                        arm,
                        allowance,
                        version,
                        i,
                        float(g),
                        float(r),
                        float(c),
                        float(n),
                    )
                    for i, g, r, c, n in zip(
                        config["ids"], gross, reference, rebate, net, strict=True
                    )
                ),
            )
            db.execute(
                "INSERT INTO postings VALUES(?,?,?,?,?,?,?,?,?)",
                (
                    month,
                    arm,
                    version,
                    allowance,
                    watermark,
                    cost,
                    float(gross.sum()),
                    float(rebate.sum()),
                    margin,
                ),
            )


def record_event(db, line, offset, high, config):
    """Only a valid, higher revision may advance event time."""
    try:
        e = json.loads(line)
        validate(e, config)
        at, kind, arm, k, v = e["at"], e["kind"], e["arm"], str(e["key"]), e["rev"]
        content = digest(
            json.dumps(
                [kind, arm, k, v, at, e["body"]], sort_keys=True, separators=(",", ":")
            ).encode()
        )
        old = db.execute("SELECT digest FROM seen WHERE id=?", (e["id"],)).fetchone()
        if old and old[0] != content:
            raise ValueError("Duplicate id with different payload")
        if kind == "clock" and high < limits(config["start"], config["end"])[1]:
            raise ValueError("Premature end marker")
    except (
        ValueError,
        KeyError,
        TypeError,
        AttributeError,
        IndexError,
        OverflowError,
    ) as error:
        db.execute(
            "INSERT OR IGNORE INTO rejected VALUES(?,?)", (offset, str(error)[:120])
        )
        return high, "rejected", False
    watermark = high - config["lateness_seconds"]
    behind = at < watermark
    if old:
        status = "duplicates"
    else:
        db.execute("INSERT INTO seen VALUES(?,?)", (e["id"], content))
        latest = db.execute(
            "SELECT version FROM latest WHERE kind=? AND arm=? AND k=?", (kind, arm, k)
        ).fetchone()
        if latest and latest[0] >= v:
            status = "stale"
        else:
            apply_event(db, e, config, offset)
            db.execute(
                "INSERT OR REPLACE INTO latest VALUES(?,?,?,?)", (kind, arm, k, v)
            )
            status = "applied"
            high = max(high, at)
    if e["tag"]:
        db.execute(
            "INSERT INTO trace VALUES(?,?,?,?,?,?,?,?,?,?)",
            (
                offset,
                e["tag"],
                kind,
                arm,
                v,
                at,
                e["arrival"],
                watermark,
                "duplicate" if status == "duplicates" else status,
                int(behind),
            ),
        )
    return high, status, behind and status == "applied"


def consume(
    work, name, state, batch_size=32, crash_at=None, redeliver=0, verify_all=False
):
    if batch_size <= 0 or redeliver < 0:
        raise ValueError("Batch size must be positive and replay count nonnegative")
    journal = work / (name + ".ndjson")
    config = json.loads((work / "config.json").read_text())
    db = sqlite3.connect(state)
    try:
        db.execute("PRAGMA journal_mode=WAL")
        db.execute("PRAGMA synchronous=FULL")
        initialize(db, journal, config)
        with journal.open("rb") as stream, journal.open("rb") as reader:
            saved, next_byte = validate_prefix(reader, db, full=verify_all)
            high = db.execute("SELECT max_time FROM checkpoint").fetchone()[0]
            begin = max(0, saved - redeliver)
            if begin < saved:
                position = db.execute(
                    "SELECT pos FROM locations WHERE offset=?", (begin,)
                ).fetchone()[0]
            else:
                position = next_byte
            initial_position = position
            stream.seek(position)
            counts = dict(applied=0, duplicates=0, stale=0, late=0, rejected=0)
            offset, pending = begin, 0

            def commit():
                nonlocal next_byte, saved
                close_windows(db, config, high - config["lateness_seconds"], reader)
                saved, next_byte = max(saved, offset), max(next_byte, position)
                db.execute(
                    """UPDATE checkpoint SET next_offset=?,next_byte=?,max_time=?,
                    applied=applied+?,duplicates=duplicates+?,stale=stale+?,late=late+?,
                    rejected=rejected+?,commits=commits+1 WHERE id=1""",
                    (saved, next_byte, high, *counts.values()),
                )
                db.commit()
                counts.update({k: 0 for k in counts})

            while line := stream.readline(MAX_LINE + 1):
                if len(line) > MAX_LINE:
                    raise ValueError("Journal record exceeds the replay limit")
                if not line.endswith(b"\n"):
                    break  # An interrupted producer may still complete this record.
                if pending == 0:
                    db.execute("BEGIN IMMEDIATE")
                    if (
                        db.execute("SELECT next_offset FROM checkpoint").fetchone()[0]
                        != saved
                    ):
                        raise RuntimeError("Another writer advanced the checkpoint")
                if offset < saved:
                    if db.execute(
                        "SELECT sha FROM locations WHERE offset=?", (offset,)
                    ).fetchone()[0] != digest(line):
                        raise ValueError("Redelivery changed an indexed record")
                else:
                    db.execute(
                        "INSERT INTO locations VALUES(?,?,?,?)",
                        (offset, position, len(line), digest(line)),
                    )
                high, status, late = record_event(db, line, offset, high, config)
                counts[status] += 1
                counts["late"] += int(late)
                if crash_at == offset:
                    os._exit(86)  # Simulated crash inside an open SQLite transaction.
                offset += 1
                position += len(line)
                pending += 1
                if pending == batch_size:
                    commit()
                    pending = 0
            if pending:
                commit()
            return dict(
                start_offset=begin,
                stop_offset=offset,
                bytes_read=position - initial_position,
            )
    finally:
        db.close()


def audit(root, db):
    h = pd.read_sql_query("SELECT h,arm,kwh,cost FROM fact ORDER BY h,arm", db)
    h["timestamp_utc"] = pd.to_datetime(h.h, unit="s", utc=True)
    p = pd.read_parquet(root / "outputs/policy/hourly.parquet").query(
        "policy=='optimized' and response=='standard' and forecast in ['weather','no_weather']"
    )
    merged = h.merge(
        p,
        left_on=["timestamp_utc", "arm"],
        right_on=["timestamp_utc", "forecast"],
        how="outer",
        validate="one_to_one",
        indicator=True,
    )
    assert merged._merge.eq("both").all() and len(merged) == 8834
    np.testing.assert_allclose(merged.cost, merged.cost_usd, rtol=0, atol=1e-9)
    np.testing.assert_allclose(merged.kwh, merged.actual_kwh, rtol=0, atol=1e-9)
    b = pd.read_parquet(root / "outputs/policy/household_monthly.parquet").query(
        "policy=='optimized' and response=='standard' and forecast in ['weather','no_weather']"
    )
    i = pd.read_sql_query(
        "SELECT c.* FROM customers c JOIN monthly USING(month,arm,allowance,version)",
        db,
    )
    q = i.merge(
        b,
        left_on=["month", "arm", "allowance", "customer"],
        right_on=["month", "forecast", "allowance", "household_id"],
        how="outer",
        validate="one_to_one",
        indicator=True,
    )
    assert q._merge.eq("both").all() and len(q) == 3600
    for a in ["gross", "rebate", "reference", "net"]:
        np.testing.assert_allclose(q[a], q[a + "_usd"], atol=1e-8, rtol=0)
    rows = pd.read_sql_query("SELECT * FROM monthly ORDER BY month,arm,allowance", db)
    m = pd.read_csv(root / "outputs/policy/portfolio_monthly.csv").query(
        "policy=='optimized' and response=='standard' and forecast in ['weather','no_weather']"
    )
    j = rows.merge(
        m,
        left_on=["month", "arm", "allowance"],
        right_on=["month", "forecast", "allowance"],
        how="outer",
        validate="one_to_one",
        indicator=True,
    )
    assert j._merge.eq("both").all() and len(j) == 36
    for a in ["gross", "reference", "net", "rebate", "cost", "margin"]:
        np.testing.assert_allclose(j[a], j[a + "_usd"], atol=1e-8, rtol=0)
    return rows, dict(
        hourly_settlements=len(merged),
        household_bills=len(q),
        monthly_ledgers=len(j),
        maximum_abs_hourly_cost_error_usd=float(
            (merged.cost - merged.cost_usd).abs().max()
        ),
        maximum_abs_monthly_margin_error_usd=float(
            (j.margin - j.margin_usd).abs().max()
        ),
    )


def experiment(root, work, out):
    from .stream_graph import build_graph

    out.mkdir(parents=True, exist_ok=True)
    prepare(root, work)
    # Each benchmark starts with a fresh SQLite database. Preserve existing user checkpoints.
    clean = work / "clean.sqlite"
    faults = work / "faults.sqlite"
    if clean.exists() or faults.exists():
        raise FileExistsError(
            "Choose a fresh experiment directory, or use consume to resume an existing checkpoint"
        )
    t = time.perf_counter()
    consume(work, "clean", clean)
    clean_seconds = time.perf_counter() - t
    with sqlite3.connect(clean) as db:
        clean_months, _ = audit(root, db)
        clean_count = db.execute("SELECT next_offset FROM checkpoint").fetchone()[0]
    crash_at = 1703
    proc = subprocess.run(
        [
            sys.executable,
            "-m",
            "src.stream_replay",
            "consume",
            "--work",
            str(work),
            "--name",
            "faults",
            "--crash-at",
            str(crash_at),
        ],
        cwd=root,
    )
    assert proc.returncode == 86
    with sqlite3.connect(faults) as db:
        offset, seen = db.execute(
            "SELECT next_offset,(SELECT count(*) FROM seen) FROM checkpoint"
        ).fetchone()
    assert offset == (crash_at // 32) * 32 and seen == offset
    t = time.perf_counter()
    recovery = consume(work, "faults", faults)
    resume_seconds = time.perf_counter() - t
    with sqlite3.connect(faults) as db:
        before, audit_report = audit(root, db)
    consume(work, "faults", faults, redeliver=64)
    no_op = consume(
        work, "faults", faults, verify_all=True
    )  # Exhausted checkpoint must be a no-op.
    with sqlite3.connect(faults) as db:
        months, _ = audit(root, db)
        pd.testing.assert_frame_equal(before, months)
        pd.testing.assert_frame_equal(
            clean_months.drop(columns="version"), months.drop(columns="version")
        )
        c = pd.read_sql_query("SELECT * FROM checkpoint", db).iloc[0].to_dict()
        trace = pd.read_sql_query("SELECT * FROM trace ORDER BY offset", db)
        assert (
            trace.query("tag=='final_rt' or tag=='final_meter'")
            .behind_watermark.eq(1)
            .all()
        )
        assert list(trace.query("tag=='obsolete_rt'").status) == ["stale"]
        assert list(trace.query("tag=='redelivered_meter'").status) == ["duplicate"]
        assert list(
            trace.query("tag=='reordered_inside_watermark'").behind_watermark
        ) == [0]
        history = pd.read_sql_query(
            "SELECT * FROM postings ORDER BY month,arm,version,allowance", db
        )
        all_bills = pd.read_sql_query(
            "SELECT * FROM customers ORDER BY month,arm,version,allowance,customer", db
        )
        keys = ["month", "arm", "version", "allowance"]
        totals = all_bills.groupby(keys).agg(
            gross=("gross", "sum"), rebate=("rebate", "sum"), net=("net", "sum")
        )
        verified = history.set_index(keys).sort_index()
        pd.testing.assert_index_equal(totals.index, verified.index)
        np.testing.assert_allclose(
            totals[["gross", "rebate"]],
            verified[["gross", "rebate"]],
            rtol=0,
            atol=1e-8,
        )
        np.testing.assert_allclose(
            totals.net - verified.cost, verified.margin, rtol=0, atol=1e-8
        )
        history.to_csv(out / "posting_versions.csv", index=False)
        all_bills.to_parquet(
            out / "customer_versions.parquet", compression="zstd", index=False
        )
        postings = (
            history[history.allowance == 0.02]
            .drop(columns="allowance")
            .reset_index(drop=True)
        )
        revised = postings.query("month=='2018-07' and arm=='weather'")
        assert len(revised) == 3 and revised.cost.max() - revised.cost.min() > 0.01
        assert db.execute("SELECT count(*) FROM dirty").fetchone()[0] == 0
        if c["rejected"] or db.execute("SELECT count(*) FROM incomplete").fetchone()[0]:
            raise ValueError("Final replay has invalid events or incomplete windows")
        for col in ["event_time", "arrival", "watermark_before"]:
            trace[col] = pd.to_datetime(trace[col], unit="s", utc=True)
        postings["watermark"] = pd.to_datetime(postings.watermark, unit="s", utc=True)
        months.to_csv(out / "monthly.csv", index=False)
        trace.to_csv(out / "fault_trace.csv", index=False)
        postings.to_csv(out / "postings.csv", index=False)
        graph = build_graph(db, out)
        db.execute("PRAGMA wal_checkpoint(TRUNCATE)")
    db.close()
    result = dict(
        backend="local SQLite WAL, single writer, FULL transaction sync",
        microbatch_events=32,
        event_time_watermark_hours=2,
        clean_input_events=int(clean_count),
        clean_runtime_seconds=round(clean_seconds, 3),
        clean_events_per_second=round(clean_count / clean_seconds, 1),
        fault_journal_events=int(c["next_offset"]),
        crash_exit_code=proc.returncode,
        crash_inside_microbatch_at_offset=crash_at,
        checkpoint_next_offset_after_crash=offset,
        rolled_back_processed_events=crash_at - offset + 1,
        replayed_tail_messages=64,
        duplicates=int(c["duplicates"]),
        stale_versions=int(c["stale"]),
        accepted_after_watermark=int(c["late"]),
        july_weather_ledger_versions=len(revised),
        resumed_seconds=round(resume_seconds, 3),
        checkpoint_fingerprint=c["fingerprint"],
        state_database_bytes=faults.stat().st_size,
        journal_bytes=(work / "faults.ndjson").stat().st_size,
        recovery_input_bytes=recovery["bytes_read"],
        exhausted_new_bytes=no_op["bytes_read"],
        posting_versions=len(history),
        customer_versions=len(all_bills),
        **audit_report,
        **graph,
    )
    (out / "evidence.json").write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "command",
        choices=["experiment", "prepare", "consume"],
        nargs="?",
        default="experiment",
    )
    parser.add_argument(
        "--work",
        type=Path,
        help="Persistent journals/checkpoints (experiment requires fresh directory)",
    )
    parser.add_argument("--name", choices=["clean", "faults"], default="clean")
    parser.add_argument(
        "--crash-at",
        type=int,
        help="Fault injection: terminate the process inside the write transaction",
    )
    parser.add_argument(
        "--redeliver",
        type=int,
        default=0,
        help="Redeliver this many committed messages before proceeding",
    )
    parser.add_argument(
        "--output", type=Path, help="Destination for experiment results"
    )
    parser.add_argument(
        "--verify-prefix",
        action="store_true",
        help="Audit the complete consumed prefix",
    )
    args = parser.parse_args()
    if args.command == "experiment":
        if args.work:
            experiment(
                ROOT,
                args.work.resolve(),
                args.output or args.work.resolve() / "results",
            )
        else:
            with tempfile.TemporaryDirectory() as t:
                experiment(ROOT, Path(t), args.output or ROOT / "outputs/stream")
    elif not args.work:
        parser.error("prepare and consume require --work")
    elif args.command == "prepare":
        prepare(ROOT, args.work)
    else:
        consume(
            args.work,
            args.name,
            args.work / (args.name + ".sqlite"),
            crash_at=args.crash_at,
            redeliver=args.redeliver,
            verify_all=args.verify_prefix,
        )


if __name__ == "__main__":
    main()
