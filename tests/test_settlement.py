"""Independent pricing controls and full-history feedback tests."""

import itertools
import unittest

import numpy as np
import pandas as pd

from src import forecast as fc
from src.bid_increments import schedule
from src.delivered_history import Supplier
from src.order_controls import TARGET, inputs
from src.pricing import Behavior, schedule as shift
from src.recovery_bound import best_saving


class SettlementTest(unittest.TestCase):
    def test_mw_breakpoints(self):
        old = np.array([0.5, 1.5, 1.9, 0.0, 1.7, 0.3])
        new = np.array([0.5, 0.0, 2.9, 0.019, 0.2, 2.4])
        price = np.array([3, -4, 6, 2, 1, -7.0])
        s = schedule(old, new, price)
        for row in s.itertuples():
            if row.probability < 1e-12:
                continue
            u = (row.start_mw + row.end_mw) / 2
            d = np.floor(0.5 + new + u) - np.floor(0.5 + old + u)
            self.assertAlmostEqual(d @ price, row.saving_usd)
        self.assertAlmostEqual(s.probability.sum(), 1)
        self.assertAlmostEqual(s.probability @ s.saving_usd, (new - old) @ price)
        self.assertAlmostEqual(
            s.saving_usd.iloc[0], (np.floor(0.5 + new) - np.floor(0.5 + old)) @ price
        )

    def test_offset_limits(self):
        np.testing.assert_allclose(schedule([0], [2], [-6]).saving_usd, -12)
        self.assertEqual(schedule([0.08], [0.16], [700]).saving_usd.iloc[0], 0)
        for invalid in ([-1], [np.inf], [], [1, 2]):
            with self.assertRaises(ValueError):
                schedule(invalid, [0.1], [90])

    def test_best_wet_cost_by_enumeration(self):
        wet = np.array([1, 2, 0, 0.5])
        prices = np.array([-0.005, 0.014, 0.1, -0.003])
        for delay, window in itertools.product([True, False], [0, 1, 3, 9]):
            feasible = [
                [j for j in range(4) if abs(i - j) <= window and (not delay or j >= i)]
                for i in range(4)
            ]
            value = max(
                wet @ (prices - prices[list(chosen)])
                for chosen in itertools.product(*feasible)
            )
            self.assertAlmostEqual(best_saving(wet, prices, window, delay), value)

    def test_optimistic_bound_includes_every_post(self):
        rng = np.random.default_rng(6893)
        for h in [23, 24, 25]:
            for delay in [True, False]:
                wt = rng.uniform(0, 0.5, size=(9, h))
                base = wt + 0.3
                active = rng.integers(2, size=9).astype(bool)
                rt = rng.normal(0.04, 0.1, size=h)
                rates = rng.uniform(0.01, 0.1, size=h)
                spec = Behavior(delay_only=delay)
                scheduled, _ = shift(base, wt, rates, active, np.ones(9), spec)
                upper = best_saving(
                    wt[active].sum(0) * spec.eligible_share, rt, 3, delay
                )
                self.assertLessEqual((base - scheduled).sum(0) @ rt, upper + 1e-12)
                self.assertLessEqual(
                    upper, best_saving(wt.sum(0), rt, h, False) + 1e-12
                )
        for bad in [-1, np.inf, np.nan]:
            with self.assertRaises(ValueError):
                best_saving([bad], [0.05], 3, True)

    def test_issued_own_history(self):
        frame = inputs()
        day = pd.date_range(fc.TEST, periods=24, freq="h").tz_convert("UTC")
        gate = frame.at[day[0], "decision_utc"]
        cutoff = fc.REFIT_END.tz_convert("UTC")
        with self.assertRaises(ValueError):
            Supplier(frame, fc.model("ridge", 300), "weather")
        frame.loc[frame.index >= fc.TEST, TARGET] = np.nan

        def issue(data):
            return Supplier(data, fc.model("ridge", 300), "weather").issue(
                day, cutoff, gate
            )

        expected = issue(frame)
        future = frame.copy()
        future.loc[future.interval_end_utc >= gate, ["temp_c", "dewpoint_c"]] = 1000
        future.loc[future.interval_end_utc.between(gate, day[0]), TARGET] = 2e6
        np.testing.assert_array_equal(issue(future), expected)
        historical = frame.copy()
        historical.loc[day[0] - pd.Timedelta(hours=48), TARGET] += 200
        self.assertGreater(abs(issue(historical) - expected).max(), 0.1)
        seller = Supplier(frame, fc.model("ridge", 300), "weather")
        seller.receive(day, np.ones(24))
        with self.assertRaises(ValueError):
            seller.receive(day, np.zeros(24))
        with self.assertRaises(ValueError):
            seller.issue(day, gate, gate)


if __name__ == "__main__":
    unittest.main()
