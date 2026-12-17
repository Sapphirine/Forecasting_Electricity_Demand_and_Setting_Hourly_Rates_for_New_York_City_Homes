"""Household credit decisions checked against direct, small schedule searches."""

from itertools import product
import unittest

import numpy as np
import pandas as pd

from src.credit_response import (
    ALLOWED,
    DEFER,
    DEST,
    POLICIES,
    RULES,
    accounts,
    choices,
    delay_cost,
)


class CreditChoices(unittest.TestCase):
    def test_exhaustive_month_including_intermediate_schedules(self):
        # A household can defer 0, 1 or 2 units each day. Minimize actual
        # outlay plus inconvenience by enumerating all 3**5 schedules.
        # Neither day-to-day credit slack nor inconvenience is fungible
        # across households.
        rng = np.random.default_rng(6893)
        shifts = np.array(list(product(range(3), repeat=5)))
        for allowance in ALLOWED:
            p = rng.uniform(7, 9, (5, 20))
            r = rng.uniform(6.5, 9, p.shape)
            unit_saving = rng.uniform(0.01, 0.5, p.shape)
            wait = rng.uniform(0.04, 0.32, p.shape)
            units = 2 * (unit_saving > wait)
            g = p - units * unit_saving
            d = units * wait
            used, costs = accounts(p, g, d, r, units, allowance)
            self.assertEqual(used.shape, (3, 5, 20))
            # Independent comparison includes partial shifts and days on
            # which a deferral would not cover its inconvenience.
            gross = p.sum(0) - shifts @ unit_saving
            paid = np.minimum(gross, (1 + allowance) * r.sum(0))
            objective = paid + shifts @ wait
            observed = costs["net_usd"] + costs["inconvenience_usd"]
            np.testing.assert_allclose(
                observed[2], objective.min(axis=0), atol=1e-10, rtol=0
            )
            self.assertTrue((observed[:2] >= objective.min(axis=0) - 1e-10).all())

    def test_prefix_decisions_use_their_own_accumulated_gross(self):
        # Skipping day one leaves a dollar of excess. If the program
        # mistakenly carried its unused lower charge, day two would move.
        p = np.array([11.0, 10.0, 9.0])[:, None]
        g = np.array([10.0, 9.0, 8.0])[:, None]
        d = np.full_like(p, 0.1)
        r = np.full_like(p, 10.0)
        q = choices(p, g, d, r, 0)
        self.assertEqual(q[1, :, 0].tolist(), [False, False, True])
        self.assertTrue(q[2].all())
        p[-1] = 30
        g[-1] = 28
        alt = choices(p, g, d, r, 0)
        np.testing.assert_array_equal(q[:2, :2], alt[:2, :2])
        self.assertFalse(alt[2].any())
        # A new month must start with zero balance.
        self.assertTrue(choices(p[1:2], g[1:2], d[1:2], r[1:2], 0)[1, 0, 0])

    def test_crossing_cap_ties_and_uncapped_zero(self):
        # A reduction in the bill is insufficient when its benefit is
        # exactly equal to the inconvenience, so cap-aware rules stay put.
        p = np.array([[11.0, 11.0, 11.0, 0.0]])
        g = np.array([[9.0, 9.0, 9.0, 0.0]])
        d = np.array([[1.0, 0.99, 1.01, 0.0]])
        r = np.array([[10.0, 10.0, 10.0, 0.0]])
        q = choices(p, g, d, r, 0)
        self.assertEqual(q[1, 0, :].tolist(), [False, True, False, False])
        np.testing.assert_array_equal(q[1], q[2])
        self.assertTrue(choices(p, g, d, r, np.inf).all())
        for bad in (np.nan, -0.1):
            with self.assertRaises(ValueError):
                choices(p, g, d, r, bad)
        for bad in (p[:, :-1], np.full_like(p, np.nan), -p, p + 1):
            with self.assertRaises(ValueError):
                choices(p, bad, d, r, 0)

    def test_delay_cost_across_clock_fold_and_zero_sum_checks(self):
        for duration in (23, 24, 25):
            change = np.zeros((2, duration))
            # Slots 1 and 2 include both local 01:00 hours on fall-back.
            change[0, [1, 2]] = [-0.75, 0.75]
            change[1, [0, 1, 2, 3]] = [-1, -0.5, 1, 0.5]
            np.testing.assert_allclose(
                delay_cost(change), np.array([0.75, 3]) * DEFER.inconvenience
            )
            for invalid in (-change, change + 1e-6):
                with self.assertRaises(ValueError):
                    delay_cost(invalid)

    def test_saved_primary_choices_and_caps(self):
        bills = pd.read_parquet(DEST / "100/rates/incentives_bills.parquet")
        keys = ["policy", "allowance", "month", "home"]
        self.assertEqual(len(bills), len(POLICIES) * len(ALLOWED) * len(RULES) * 600)
        self.assertFalse(bills.duplicated(keys + ["rule"]).any())
        ref = bills[bills.rule == "gross"].set_index(keys)
        limit = (1 + ref.index.get_level_values("allowance")) * ref.reference_usd
        original = np.minimum(ref.passive_gross_usd, limit)
        best = np.minimum(ref.gross_usd + ref.inconvenience_usd, limit)
        for name, rows in bills.groupby("rule"):
            rows = rows.set_index(keys).loc[ref.index]
            np.testing.assert_allclose(
                rows.net_usd, np.minimum(rows.gross_usd, limit), rtol=0, atol=1e-9
            )
            np.testing.assert_allclose(
                rows.net_gain_usd,
                original - rows.net_usd - rows.inconvenience_usd,
                rtol=0,
                atol=1e-9,
            )
            inactive = rows[~rows.active]
            self.assertTrue((inactive.shifted_kwh == 0).all())
            objective = rows.net_usd + rows.inconvenience_usd
            if name == "full_month":
                np.testing.assert_allclose(best, objective, rtol=0, atol=1e-9)
            else:
                self.assertTrue((objective >= best - 1e-9).all())
