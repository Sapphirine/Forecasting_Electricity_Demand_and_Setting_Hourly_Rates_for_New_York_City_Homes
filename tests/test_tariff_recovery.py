"""Independent LP, price-difference invariance and rejection checks for recovery prices."""

from pathlib import Path
import unittest

import numpy as np
import pandas as pd
from scipy.optimize import linprog
from scipy.sparse import eye, hstack, vstack, csr_matrix

from src.pricing import schedule, Behavior
from src.tariff_recovery import break_even, charges


def minimum_increase(gross, monthly, flat, cap, cost):
    """Minimize the adder, allowing each customer to pay any amount up to both ceilings."""
    n = len(monthly)
    left = [hstack([-monthly[:, None], eye(n)])]
    right = [gross]
    if np.isfinite(cap):
        left.append(hstack([-(1 + cap) * monthly[:, None], eye(n)]))
        right.append((1 + cap) * flat * monthly)
    left.append(csr_matrix(np.r_[0.0, -np.ones(n)][None, :]))
    right.append(np.array([-cost]))
    res = linprog(
        np.r_[1.0, np.zeros(n)],
        A_ub=vstack(left, format="csr"),
        b_ub=np.concatenate(right),
        bounds=(0, None),
        method="highs",
    )
    if not res.success:
        raise ValueError("Unexpected LP failure")
    return res.x


class ReferencePrice(unittest.TestCase):
    def test_all_primary_prices_and_caps_against_highs(self):
        folder = Path("outputs/validation/nested/100/rates")
        bills = pd.read_parquet(folder / "bills.parquet")
        ledger = pd.read_parquet(folder / "hourly.parquet")
        costs = ledger.groupby("policy").cost_usd.sum()
        f = ledger[ledger.policy == "flat"].rate.iloc[0]
        results = pd.read_csv(folder / "recovery_prices.csv")
        self.assertEqual(len(results), 44)
        for row in results.itertuples():
            with self.subTest(tariff=row.policy, cap=row.allowance):
                b = bills[bills.policy == row.policy]
                monthly = (b.ref / f).to_numpy()
                gross = b.gross.to_numpy()
                adder, *receipts = minimum_increase(
                    gross, monthly, f, row.allowance, costs[row.policy]
                )
                self.assertAlmostEqual(100 * adder, row.adder_cents, places=9)
                self.assertAlmostEqual(
                    100 * (f + adder), row.funded_reference_cents, places=9
                )
                np.testing.assert_allclose(
                    receipts,
                    charges(gross, monthly, f, row.allowance, adder),
                    rtol=0.0,
                    atol=1e-7,
                )
                self.assertEqual(
                    (np.asarray(receipts) > 1.02 * b.ref.to_numpy() + 1e-8).sum(),
                    row.old_ceiling_violations,
                )
                if row.allowance == 0.02:
                    self.assertLess(row.old_reference_margin_usd, 0.0)
                    if row.policy == "peak":
                        self.assertEqual(row.old_ceiling_violations, 600)

    def test_adders_preserve_daily_allocations(self):
        rng = np.random.default_rng(6893)
        for hours in (23, 24, 25):
            base = rng.uniform(0.3, 1.5, (7, hours))
            wet = base * rng.uniform(0, 0.2, base.shape)
            active = np.arange(7) % 3 != 0
            cap = np.full(7, 2.0)
            price = rng.uniform(0.02, 0.06, hours)
            for delay in (True, False):
                settings = Behavior(delay_only=delay)
                a, w = schedule(base, wet, price, active, cap, settings)
                b, v = schedule(base, wet, price + 0.00332230, active, cap, settings)
                np.testing.assert_array_equal(a, b)
                np.testing.assert_array_equal(w, v)
                np.testing.assert_allclose(
                    b @ (price + 0.00332230) - a @ price,
                    base.sum(1) * 0.00332230,
                    atol=1e-13,
                    rtol=0.0,
                )

    def test_credit_thresholds_invalid_and_empty_inputs(self):
        u = np.array([30.0, 50.0, 0.0])
        g = np.array([0.9, 2.041, 0.0])
        # A small rise lets the second household leave the cap.
        for x in (0.0, 0.0005, 0.001, 0.01):
            cost = charges(g, u, 0.04, 0.02, x).sum()
            self.assertAlmostEqual(x, break_even(g, u, 0.04, 0.02, cost), places=12)
        for args in [
            ([], [], 0.04, 0.02, 5.0),
            ([1], [0], 0.04, 0.02, 5.0),
            (g, u, -1.0, 0.02, 5.0),
            (g, u, 0.04, np.nan, 5.0),
            (g, u, 0.04, 0.02, 1.0),
            (g, u, 0.04, -1.0, 5.0),
        ]:
            with self.assertRaises(ValueError):
                break_even(*args)
