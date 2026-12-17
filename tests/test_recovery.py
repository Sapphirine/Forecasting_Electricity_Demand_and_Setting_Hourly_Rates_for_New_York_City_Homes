"""Recovery, solver and physical-hour invariants without network access."""

import json
from contextlib import closing
from pathlib import Path
import sqlite3
import subprocess
import sys
import tempfile
import unittest

import numpy as np
import pandas as pd
import pyarrow as pa
import torch

from src.gpu_system_engines import validate_batch
from src.regional_controls import spread_order, scenario_order, eligible_rows
from src.physical_thermal_mpc import actuator_coefficients, riccati_step
from src.stream_events import event, pack, epoch, write_journal, TZ
from src.stream_replay import consume
from src.stream_journal import day_hours


class Recovery(unittest.TestCase):
    def setUp(self):
        work = tempfile.TemporaryDirectory()
        self.addCleanup(work.cleanup)
        self.work = Path(work.name)
        self.config = dict(
            ids=[11],
            flat=0.12,
            arms=["no_weather", "weather"],
            start="2018-07",
            end="2018-08",
            lateness_seconds=7200,
        )
        (self.work / "config.json").write_text(json.dumps(self.config))
        self.state = self.work / "clean.sqlite"
        self.path = self.work / "clean.ndjson"
        self.start = epoch(pd.Timestamp("2018-07-01", tz=TZ))

    def read(self, sql):
        with closing(sqlite3.connect(self.state)) as db:
            return db.execute(sql).fetchall()

    def ingest(self, **options):
        return consume(self.work, "clean", self.state, batch_size=7, **options)

    def price(self, hour, rev=1):
        h = self.start + hour * 3600
        return event("rt_price", h, h + 3600, dict(price=33.0), rev=rev)

    def test_stream_watermark_poison_and_append_resume(self):
        original = [self.price(i) for i in range(24)]
        write_journal(self.path, original)
        self.ingest()
        saved = self.path.stat().st_size
        poisoned = dict(original[0], at=4070908800, arrival=4070908800)
        late_id = event("clock", "end", 4070908800, {})
        batch = [
            poisoned,
            late_id,
            original[0],
            self.price(0, 0),
            *[self.price(i) for i in range(24, 48)],
        ]
        with self.path.open("ab") as stream:
            for row in batch:
                stream.write((json.dumps(row) + "\n").encode())
            stream.write(b'{"id":')
        d = self.ingest()
        self.assertEqual(d["start_offset"], 24)
        self.assertEqual(d["bytes_read"], self.path.stat().st_size - saved - 6)
        self.assertEqual(
            self.read(
                "SELECT max_time,applied,rejected,duplicates,stale FROM checkpoint"
            ),
            [(self.start + 48 * 3600, 48, 2, 1, 1)],
        )
        self.assertEqual(self.ingest()["bytes_read"], 0)
        self.assertEqual(self.read("SELECT COUNT(*) FROM postings"), [(0,)])
        with self.path.open("ab") as stream:
            stream.write(b"null}\n")
        self.ingest(verify_all=True)
        self.assertEqual(self.read("SELECT rejected FROM checkpoint"), [(3,)])
        self.ingest(redeliver=7)
        self.assertEqual(self.read("SELECT COUNT(*) FROM rt"), [(48,)])

    def test_two_month_crash_revisions_and_missing_end(self):
        self.config["arms"] = ["no_weather"]
        (self.work / "config.json").write_text(json.dumps(self.config))
        arm = self.config["arms"][0]
        events = []
        for day in pd.date_range("2018-07-01", "2018-08-31"):
            key = day.strftime("%Y-%m-%d")
            hours, (gate, post) = day_hours(key)
            events += [
                event(
                    "purchase",
                    key,
                    gate,
                    dict(hours=hours, q=[0.5] * 24, cycle=None, available=None),
                    arm,
                ),
                event(
                    "tariff",
                    key,
                    post,
                    dict(hours=hours, da=[20.0] * 24, rates=[0.12] * 24),
                    arm,
                ),
            ]
            for h in hours:
                events.append(
                    event(
                        "meter",
                        h,
                        h + 3600,
                        dict(base=pack([1.0]), load=pack([1.0])),
                        arm,
                    )
                )
                events.append(event("rt_price", h, h + 3600, dict(price=30.0)))
        write_journal(self.path, events)
        result = subprocess.run(
            [
                sys.executable,
                "-m",
                "src.stream_replay",
                "consume",
                "--work",
                str(self.work),
                "--crash-at",
                "47",
            ],
            capture_output=True,
        )
        self.assertEqual(result.returncode, 86, result.stderr)
        self.assertEqual(self.read("SELECT next_offset FROM checkpoint"), [(32,)])
        self.assertEqual(self.read("SELECT count(*) FROM seen"), [(32,)])
        consume(self.work, "clean", self.state, redeliver=20)
        # The incomplete watermark leaves August open even with all readings.
        self.assertEqual(
            self.read("SELECT month,count(*) FROM monthly GROUP BY month"),
            [("2018-07", 3)],
        )
        high = epoch(pd.Timestamp("2018-09-01", tz=TZ))

        def revision(rev, price):
            return dict(self.price(0, rev), body=dict(price=price), arrival=high)

        with self.path.open("a") as f:
            for change in [
                revision(1, 30.01),
                revision(3, 40.0),
                revision(2, 50.0),
                event("clock", "end", high + 3 * 3600, {}),
            ]:
                print(json.dumps(change), file=f)
        self.ingest(verify_all=True)
        self.assertEqual(
            self.read("SELECT rejected,stale,late,duplicates FROM checkpoint"),
            [(1, 1, 1, 20)],
        )
        self.assertEqual(
            self.read("SELECT reason FROM rejected"),
            [("Duplicate id with different payload",)],
        )
        aggregate = "SELECT month,version,cost,gross,rebate,net,margin FROM monthly ORDER BY month,allowance"
        stored = self.read(aggregate)
        self.assertEqual(len(stored), 6)
        for month, version, cost, gross, rebate, net, margin in stored:
            self.assertEqual(version, 2 if month == "2018-07" else 1)
            self.assertAlmostEqual(
                cost, 744 * 0.025 + (0.005 if month == "2018-07" else 0), places=11
            )
            self.assertAlmostEqual(net, 744 * 0.12, places=10)
            self.assertAlmostEqual(margin, net - cost, places=10)
        self.assertEqual(self.read("SELECT count(*) FROM customers"), [(9,)])
        # Never seed the independent single pass with the recovered database.
        path = self.work / "fresh.sqlite"
        consume(self.work, "clean", path, batch_size=32)
        with closing(sqlite3.connect(path)) as db:
            self.assertEqual(stored, db.execute(aggregate).fetchall())

    def test_partial_record_then_corrupt_prefix(self):
        rows = [self.price(i) for i in range(10)]
        write_journal(self.path, rows)
        encoded = (json.dumps(self.price(10)) + "\n").encode()
        with self.path.open("ab") as stream:
            stream.write(encoded[:8])
        self.ingest()
        self.assertEqual(self.read("SELECT applied FROM checkpoint"), [(10,)])
        with self.path.open("ab") as stream:
            stream.write(encoded[8:])
        self.ingest()
        self.assertEqual(self.read("SELECT applied FROM checkpoint"), [(11,)])
        with self.path.open("r+b") as stream:
            stream.seek(10)
            stream.write(b"!")
        with self.assertRaisesRegex(ValueError, "prefix"):
            self.ingest()
        self.assertEqual(self.read("SELECT applied FROM checkpoint"), [(11,)])

    def test_closed_incomplete_window(self):
        # No July meter arrived. Report the gap instead of issuing a partial bill.
        write_journal(self.path, [self.price(0), self.price(31 * 24 + 3)])
        self.ingest()
        self.assertEqual(
            self.read("SELECT month,missing FROM incomplete"), [("2018-07", 744)] * 2
        )
        self.assertEqual(self.read("SELECT COUNT(*) FROM customers"), [(0,)])

    def test_bad_meter_and_changed_config(self):
        m = event(
            "meter",
            self.start,
            self.start + 3600,
            dict(base=pack([1.0]), load=pack([np.nan])),
            "weather",
        )
        write_journal(self.path, [m, self.price(0)])
        self.ingest()
        self.assertEqual(self.read("SELECT applied,rejected FROM checkpoint"), [(1, 1)])
        (self.work / "config.json").write_text(json.dumps(dict(self.config, flat=0.1)))
        with self.assertRaisesRegex(ValueError, "Incompatible"):
            self.ingest()


class Controls(unittest.TestCase):
    def test_spread_exchange_matches_finite_lp(self):
        rng = np.random.default_rng(144)
        for length in [1, 6, 23, 24, 25]:
            base = rng.uniform(0, 5000, length)
            paths = rng.normal(size=(56, length)) * 15.0
            greedy = spread_order(base, paths.mean(0))
            optimum = scenario_order(base, paths, risk=0)
            np.testing.assert_allclose(greedy, optimum, atol=1e-7, rtol=0)
            np.testing.assert_allclose(spread_order(base, np.ones_like(base)), base)
            np.testing.assert_allclose(scenario_order(base, np.zeros_like(paths)), base)
        with self.assertRaises(ValueError):
            scenario_order([-1], np.ones((4, 1)))

    def test_release_mask_works_with_revisions(self):
        gate = pd.Timestamp("2022-01-01 04:00", tz=TZ)
        dates = pd.date_range("2021-12-22", periods=10)
        releases = list((dates + pd.Timedelta(days=1)).tz_localize(TZ))
        releases[7] = gate
        releases[9] = gate + pd.Timedelta(hours=2)
        np.testing.assert_array_equal(
            eligible_rows(dates, pd.DatetimeIndex(releases), gate, 3), [5, 6, 8]
        )

    def test_timestamps_checked_before_aggregation(self):
        idx = pd.date_range("2018-01-01", periods=4, freq="h", tz="UTC")

        def batch(t, v=1.0):
            return pa.record_batch(
                [
                    pa.array([t], type=pa.timestamp("ns", tz="UTC")),
                    pa.array([v]),
                    pa.array([0.1]),
                ],
                names=["t", "base", "flex"],
            )

        validate_batch(batch(idx[1]), idx)
        for t in (
            idx[0] - pd.Timedelta(hours=1),
            idx[0] + pd.Timedelta(seconds=1),
            idx[-1] + pd.Timedelta(hours=1),
        ):
            with self.assertRaises(ValueError):
                validate_batch(batch(t), idx)
        for v in (0.001, np.nan, np.inf):
            with self.assertRaises(ValueError):
                validate_batch(batch(idx[2], v), idx)

    def test_near_idle_action_has_stable_continuation(self):
        home = pd.DataFrame(
            [
                dict(
                    R_oa=5.0,
                    R_am=2.0,
                    C_air=2.0,
                    C_mass=4.0,
                    setpoint_c=26.0,
                    gain_kw=1.0,
                    P_rated=16.0,
                    cop_slope=0.10,
                    opposite_electric_share=0.0,
                )
            ]
        )
        p = actuator_coefficients(home, torch.device("cpu"))
        zero = p.new_zeros((5, 1))
        # 21 C exactly cancels the assumed internal gain. The continuation
        # Hessian must be invariant to the sign of a rounding residue.
        values = [
            riccati_step(zero, p, torch.tensor(t, dtype=torch.float64), 0.04, -1)[0]
            for t in (21.0 - 1e-13, 21.0, 21.0 + 1e-13)
        ]
        for current in values[1:]:
            torch.testing.assert_close(current[:3], values[0][:3], rtol=0, atol=1e-13)


if __name__ == "__main__":
    unittest.main()
