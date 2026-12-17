"""Reconcile the public CSVs without the optional ResStock or NYISO inputs."""

from pathlib import Path
import unittest

import numpy as np
import pandas as pd

from src.pricing import schedule

RESULTS = Path(__file__).resolve().parents[1] / "outputs/validation/paired_years"


class PairedYears(unittest.TestCase):
    def test_hour_weighted_scores(self):
        totals = pd.read_csv(RESULTS / "forecast_summary.csv")
        months = pd.read_csv(RESULTS / "monthly_scores.csv")
        blocks = pd.read_csv(RESULTS / "block_sensitivity.csv")
        self.assertEqual(len(totals), 4)
        self.assertEqual(len(months), 36)
        self.assertEqual(len(blocks), 6)
        for row in totals.itertuples():
            study = {
                "first 250 homes": "2012 to 2018 original 250 homes",
                "other 250 homes": "2012 to 2018 other 250 homes",
            }.get(row.cohort, row.cohort)
            g = months[months.study == study]
            self.assertEqual(g.hours.sum(), row.hours)
            self.assertEqual(row.hours, 4417 if row.models == 100 else 8592)
            self.assertEqual(g.month.nunique(), 6 if row.models == 100 else 12)
            for name in ("history_mae_kwh", "weather_mae_kwh"):
                self.assertAlmostEqual(np.average(g[name], weights=g.hours), getattr(row, name))
            self.assertAlmostEqual(g.procurement_saving_usd.sum(), row.procurement_saving_usd)
            self.assertEqual((g.procurement_saving_usd > 0).sum(), row.months_with_lower_cost)
            self.assertEqual((g.history_mae_kwh > g.weather_mae_kwh).sum(), row.months_with_lower_mae)
            if row.models == 250:
                b = blocks[blocks.cohort == row.cohort]
                self.assertEqual(set(b.block_days), {7, 14, 28})
                np.testing.assert_allclose(
                    b.observed_mae_improvement, row.history_mae_kwh - row.weather_mae_kwh
                )
                np.testing.assert_allclose(b.mean_daily_saving_usd * b.days, row.procurement_saving_usd)
                self.assertLess(b[["max_weather_order_mw", "max_history_order_mw"]].max().max(), 0.5)
                self.assertTrue((b.standalone_rounded_total_saving_usd == 0).all())

    def test_signed_settlement_and_blocks(self):
        daily = pd.read_csv(RESULTS / "retail_daily.csv", parse_dates=["day"])
        intervals = pd.read_csv(RESULTS / "retail_intervals.csv")
        totals = pd.read_csv(RESULTS / "retail_summary.csv", parse_dates=["start", "end"])
        for label in ("spring_2012", "strip_2017"):
            g = daily[daily.reference == label].set_index("day")
            self.assertTrue(g.index.equals(pd.date_range("2018-01-08", "2018-12-31")))
            np.testing.assert_allclose(g.order + g.response, g.combined, rtol=0, atol=1e-9)
            np.testing.assert_allclose(g.screen + g.signal, g.response, rtol=0, atol=1e-9)
            for row in totals[totals.reference == label].itertuples():
                period = g.loc[row.start : row.end]
                self.assertEqual(len(period), row.days)
                for key in ("order", "response", "combined", "screen", "signal"):
                    self.assertAlmostEqual(period[key].sum(), getattr(row, key + "_usd"))
            # Draw blocks with explicit indices, independent of the production prefix sums.
            for length in (7, 14, 28):
                rng = np.random.default_rng(6893)
                starts = rng.integers(0, 359 - length, (4000, int(np.ceil(358 / length))))
                ix = (starts[:, :, None] + np.arange(length)).reshape(4000, -1)[:, :358]
                rows = intervals[(intervals.family == label) & (intervals.block_days == length)]
                self.assertEqual(len(rows), 5)
                for bound in rows.itertuples():
                    samples = g[bound.contrast].to_numpy()[ix].sum(axis=1)
                    np.testing.assert_allclose(
                        np.quantile(samples, [0.025, 0.975]),
                        [bound.total_lo_usd, bound.total_hi_usd],
                        atol=1e-8,
                        rtol=0,
                    )
                    self.assertAlmostEqual(bound.total_usd, g[bound.contrast].sum())

    def test_fixed_load_can_be_added_after_scheduling(self):
        rng = np.random.default_rng(6893)
        for hours in (23, 24, 25):
            wet = rng.random((6, hours))
            fixed = rng.random((6, hours))
            args = wet, rng.random(hours), np.array([True, False] * 3), rng.random(6)
            full, moved = schedule(fixed + wet, *args)
            reduced, projected = schedule(wet, *args)
            np.testing.assert_allclose(full, fixed + reduced, atol=1e-12, rtol=0)
            np.testing.assert_array_equal(moved, projected)
