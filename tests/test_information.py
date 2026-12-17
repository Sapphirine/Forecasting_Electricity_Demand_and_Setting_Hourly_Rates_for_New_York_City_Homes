"""Information-set, clock and uncertainty tests on the distributed inputs."""

import subprocess
import sys
import unittest
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge

from src import mfred
from src.forecast import weekly_naive, features, TZ
from src.inference import hac, holm, paired, block_means, block_starts
from src.market_clock import local_gate, latest_before, score
from src.order_controls import inputs, TARGET
from src.tsfm_calibration import _correction, calibrate, SETTLEMENT_DELAY
from src.weather_forecast import select_cycle

ROOT = Path(__file__).resolve().parents[1]
HOUR = pd.Timedelta(hours=1)


class Clocks(unittest.TestCase):
    def test_p7_reconstruction_rejects_changed_values_dates_and_hours(self):
        from src.operator_forecast import compare_forecasts

        archived = pd.read_parquet(ROOT / "data/forecast_upgrade/operator.parquet")
        # Include the repeated November hour in New York.
        part = archived.loc["2018-11-04 05:00":"2018-11-04 06:00"].copy()
        self.assertEqual(len(part), 2)
        compare_forecasts(part.copy(), part)
        for name in ("operator", "older"):
            for suffix, value in (
                ("_mw", 6500.01234),
                ("_file_date", "2018-12-01"),
                ("_available_utc", pd.Timestamp("2018-11-04", tz="UTC")),
            ):
                wrong = part.copy()
                wrong.loc[part.index[1], name + suffix] = value
                with (
                    self.subTest(column=name + suffix),
                    self.assertRaises(AssertionError),
                ):
                    compare_forecasts(wrong, part)
        with self.assertRaises(ValueError):
            compare_forecasts(part.iloc[::-1], part)
        with self.assertRaises(ValueError):
            compare_forecasts(pd.concat([part, part]), part)

    def test_archive_scope_has_an_explicit_preceding_month(self):
        from src.market_clock import paths

        full = list(paths("2014-01-01", "2026-10-31"))
        self.assertEqual(len(set(full)), 155)
        self.assertEqual(full[0][0].name, "20131201isolf_csv.zip")
        self.assertEqual(full[-1][0].name, "20261001isolf_csv.zip")
        self.assertEqual(len(list(paths())), 60)

    def test_archived_market_decision_uses_latest_eligible_date_and_keeps_two_folds(
        self,
    ):
        from src.market_clock import historical_day

        day = pd.Timestamp("2018-11-04")
        index = pd.date_range("2018-11-04", periods=25, freq="h", tz=TZ).tz_convert(
            "UTC"
        )
        gate = local_gate(day, 4)
        first = day - pd.Timedelta(days=2)
        values = np.arange(25, dtype=float) + 3000.0
        # A later file falls exactly on the 04:00 decision, and an older
        # forecast is the last one available to both conservative rules.
        choices = {
            day: (gate + 3 * HOUR, gate + 15 * HOUR, values + 2),
            day - pd.Timedelta(days=1): (gate, gate + 12 * HOUR, values + 1),
            first: (gate - 22 * HOUR, gate - 10 * HOUR, values),
        }
        panel = pd.DataFrame(index=index)
        for key in ("older", "operator"):
            panel[key + "_mw"] = values
            panel[key + "_available_utc"] = gate - 10 * HOUR
            panel[key + "_file_date"] = first.date().isoformat()
        result = historical_day(day, panel, choices)
        self.assertEqual(result["early_lead_days"], 2)
        self.assertEqual(result["close_lead_days"], 1)
        self.assertEqual(result["early_mismatched_hours"], 0)
        self.assertEqual(result["close_mismatched_hours"], 25)
        with self.assertRaisesRegex(ValueError, "delivery hours"):
            historical_day(day, panel.drop(index[1]), choices)
        bad = panel.copy()
        bad.iloc[1, bad.columns.get_loc("operator_available_utc")] = gate
        with self.assertRaisesRegex(ValueError, "clock"):
            historical_day(day, bad, choices)
        bad = panel.copy()
        bad.iloc[2, bad.columns.get_loc("older_mw")] += 0.1
        with self.assertRaises(AssertionError):
            historical_day(day, bad, choices)

    def test_p7_archive_vintage_clock(self):
        ledger = pd.read_parquet(ROOT / "outputs/validation/operator_hours.parquet")
        self.assertEqual(len(ledger), 43080)
        for name, hour in (
            ("early", 4),
            ("close", 5),
            ("later", 8.25),
            ("post", 16),
            ("buffered", 4),
        ):
            gate = (
                (ledger.delivery - pd.Timedelta(days=1) + hour * HOUR)
                .dt.tz_localize(TZ)
                .dt.tz_convert("UTC")
            )
            self.assertTrue((ledger[name + "_release"] < gate).all())
            lead = (ledger.delivery - ledger[name + "_file"]).dt.days
            np.testing.assert_array_equal(lead, ledger[name + "_lead"])
        self.assertTrue(ledger.early_lead.ge(1).all())
        self.assertTrue(ledger.post_lead.eq(0).any())
        self.assertTrue(ledger.post_lead.gt(0).any())
        self.assertTrue((ledger.first_target_release >= ledger.decision_utc).all())
        pd.testing.assert_frame_equal(
            score(ledger), pd.read_csv(ROOT / "outputs/validation/operator_scores.csv")
        )
        gate = local_gate("2026-11-01", 4)
        choices = [(0, gate - HOUR, 7), (1, gate, 99), (2, gate + HOUR, 101)]
        self.assertEqual(latest_before(choices, gate)[2], 7)

    def test_strict_forecast_no_leakage(self):
        frame = inputs()
        day = frame.index.tz_convert(TZ).strftime("%Y-%m-%d") == "2018-11-04"
        gate = frame.loc[day, "decision_utc"].iat[0]
        modified = frame.copy()
        modified.loc[
            modified.index >= gate - HOUR, [TARGET, "temp_c", "dewpoint_c"]
        ] += 5000
        modified.loc[
            modified.assumed_available_utc >= gate,
            ["forecast_temp_c", "forecast_dewpoint_c"],
        ] = 0.0
        for arm in ("weather", "no_weather"):
            x, alt = (features(f, TARGET, arm) for f in (frame, modified))
            mask = (frame.index < gate - 72 * HOUR) & x.notna().all(axis=1)
            fit = Ridge(alpha=300.0).fit(x[mask], frame.loc[mask, TARGET])
            np.testing.assert_array_equal(fit.predict(x[day]), fit.predict(alt[day]))
        modified.loc[day, "assumed_available_utc"] = gate
        with self.assertRaises(ValueError):
            features(modified, TARGET, "weather")
        late_only = {gate - 6 * HOUR: pd.DataFrame(index=frame.index[day])}
        with self.assertRaises(ValueError):
            select_cycle(late_only, frame.index[day], gate)

    def test_mfred_ends_strictly_before_0400(self):
        panel, market = mfred.load()
        y = panel.sum(axis=1)
        day = y.index.tz_convert(TZ).strftime("%Y-%m-%d") == "2022-11-06"
        gate = market.loc[day, "decision_utc"].iat[0]
        raw = mfred.features(y, market)["weather"]
        alt = mfred.features(y.where(y.index < gate - HOUR, -2000.0), market)["weather"]
        mask = (y.index < gate - 48 * HOUR) & raw.notna().all(axis=1)
        fit = Ridge(alpha=100.0).fit(raw[mask], y[mask])
        np.testing.assert_array_equal(fit.predict(raw[day]), fit.predict(alt[day]))
        np.testing.assert_array_equal(
            raw.loc[day, "latest_hour"], y.loc[gate - 2 * HOUR]
        )
        legacy = mfred.features(y, market, strict_cutoff=False)["history"]
        np.testing.assert_array_equal(
            legacy.loc[day, "latest_hour"], y.loc[gate - HOUR]
        )

    def test_weekly_naive_dst(self):
        idx = pd.date_range("2018-10-26", "2018-11-19", tz=TZ, freq="h").tz_convert(
            "UTC"
        )
        y = pd.Series(np.arange(len(idx)), index=idx)
        repeated = idx.tz_convert(TZ).strftime("%Y-%m-%d %H") == "2018-11-04 01"
        self.assertEqual(repeated.sum(), 2)
        self.assertEqual(
            weekly_naive(y).loc[pd.Timestamp("2018-11-11 01:00", tz=TZ)],
            y[repeated].mean(),
        )
        self.assertEqual(weekly_naive(y)[repeated].nunique(), 1)

    def test_delayed_calibration_uses_only_released_errors(self):
        idx = pd.date_range("2022-01-01", periods=24 * 14, tz="UTC", freq="h")
        test = idx >= idx[24 * 7]
        trace = pd.DataFrame(
            dict(
                timestamp_utc=idx,
                actual=np.linspace(1.0, 3.0, len(idx)),
                q10=1.0,
                q90=2.0,
                period=np.where(test, "test", "val"),
                cutoff_utc=idx.normalize() - 20 * HOUR,
            )
        )
        gate = trace.cutoff_utc.iloc[-1]
        a = calibrate(trace)
        trace.loc[idx + HOUR + SETTLEMENT_DELAY > gate, "actual"] += 1000
        b = calibrate(trace)
        pd.testing.assert_frame_equal(
            a.drop(columns="actual"), b.drop(columns="actual"), check_exact=True
        )
        self.assertTrue(
            (a.last_calibration_label_end_utc + SETTLEMENT_DELAY <= a.cutoff_utc).all()
        )
        self.assertGreater(a.aci_feedback_hours.iloc[-1], 0)
        for scores, alpha in (
            ([], 0.5),
            ([1, np.inf], 0.45),
            ([1, 2], 0.01),
            ([1, 2], 1.0),
            ([1], np.nan),
        ):
            with self.assertRaises(ValueError):
                _correction(scores, alpha)

    def test_python_optimize_flag_resilience(self):
        result = subprocess.run(
            [sys.executable, "-O", "-m", "src.validate_alignment"],
            cwd=ROOT,
            capture_output=True,
            text=True,
            timeout=10,
        )
        self.assertNotEqual(result.returncode, 0)
        self.assertIn(
            "ValueError: Verification requires Python assertions", result.stderr
        )


class Inference(unittest.TestCase):
    def test_nonwrapping_block_draws(self):
        series = np.arange(184.0)
        for k in (7, 14, 28):
            starts = block_starts(len(series), k, draws=53)
            samples = (starts[:, :, None] + np.arange(k)).reshape(len(starts), -1)[
                :, : len(series)
            ]
            self.assertLess(samples.max(), len(series))
            np.testing.assert_allclose(
                block_means(series, k, draws=53), series[samples].mean(1)
            )
        with self.assertRaises(ValueError):
            paired(
                pd.DataFrame(
                    {"x": [0.0, 1.0]},
                    index=pd.to_datetime(["2020-01-01", "2020-01-03"]),
                ),
                "gap",
            )

    def test_hac_and_family(self):
        x = np.arange(-10.0, 11.0)
        se, p = hac(x, 0)
        self.assertAlmostEqual(se, np.std(x) / np.sqrt(len(x)))
        self.assertEqual(p, 1.0)
        np.testing.assert_allclose(
            holm([0.4, 0.02, 0.01, 0.02]), [0.4, 0.06, 0.04, 0.06]
        )


if __name__ == "__main__":
    unittest.main()
