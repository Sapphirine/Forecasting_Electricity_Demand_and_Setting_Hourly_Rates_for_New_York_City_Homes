"""Small independent tests for settlement, constrained response and tariff clearing."""

import unittest

import numpy as np
import pandas as pd
import torch
from scipy.optimize import minimize_scalar

from src import pricing as pr, physical_thermal_mpc as thermal
from src.citywide_bilevel import response_curves, wet_responses, clear_exact_tariff
from src.gpu_tariff_benchmark import compile_plan, dense_schedule
from src.multizone_cvar import projected_delta
from src.purchase_contest import daily_outcomes
from src.simulate import bill_change
from src.tariff_followers import exact_schedule
from src.transport import transport

DT = torch.float64


class PurchaseIdentity(unittest.TestCase):
    def setUp(self):
        # UTC keeps both 01:00 local hours on the fall clock change.
        clock = pd.date_range("2018-11-04 05:00", periods=2, freq="h", tz="UTC")
        self.q = pd.DataFrame(
            {
                "quanto_purchase_kwh": [12345.0, 14000.0],
                "ridge_weather_kwh": [12222.0, 13555.0],
            },
            index=clock,
        )
        self.saved = self.q.assign(stochastic_purchase_kwh=self.q.quanto_purchase_kwh)

    def test_same_ledger_exact_even_when_refit_drift_is_small(self):
        from src.citywide_bilevel import check_purchase_ledger

        refit = self.q.copy()
        refit.loc[refit.index[0], "quanto_purchase_kwh"] += 3.1e-11
        self.assertGreater(check_purchase_ledger(self.saved, refit), 0)
        for col in ("stochastic_purchase_kwh", "quanto_purchase_kwh"):
            changed = self.saved.copy()
            key = changed.index[1]
            changed.loc[key, col] = np.nextafter(changed.loc[key, col], np.inf)
            with self.assertRaises(AssertionError):
                check_purchase_ledger(changed, self.q)

    def test_independent_refit_checks_entire_frame_and_hours(self):
        from src.citywide_bilevel import check_purchase_ledger

        for col in self.q.columns:
            refit = self.q.copy()
            refit.loc[refit.index[0], col] += 2e-9
            with self.assertRaises(AssertionError):
                check_purchase_ledger(self.saved, refit)
        with self.assertRaises(AssertionError):
            check_purchase_ledger(self.saved, self.q.iloc[::-1])
        with self.assertRaises(ValueError):
            check_purchase_ledger(self.saved, pd.concat([self.q, self.q]))
        invalid = self.q.copy()
        invalid.iloc[0, 0] = np.nan
        with self.assertRaises(ValueError):
            check_purchase_ledger(self.saved, invalid)

    def test_revised_outputs_stay_separate_from_archived_and_cpu_builds(self):
        from types import SimpleNamespace
        from src import citywide_bilevel as city

        frozen = SimpleNamespace(OUT=city.OUT)
        for version, name in (
            ("2.15.0+cpu", "citywide"),
            ("2.15.0+cu132", "citywide_cu132"),
        ):
            self.assertEqual(
                city.destination(True, None, version),
                city.ROOT / "outputs/validation" / name,
            )
            self.assertEqual(
                city.destination(False, None, version), city.ROOT / "build" / name
            )
            for checking in (True, False):
                self.assertEqual(city.destination(checking, frozen, version), city.OUT)

    def test_thermal_source_pairs_reject_unrecorded_revisions(self):
        from src import thermal_validation as v
        from src.thermal_bilevel import checkpoint_identity

        host = checkpoint_identity("cooling")["source_sha256"]
        self.assertEqual(host, v.HOST_REPLAY)
        for mode in ("cooling", "upgrade12"):
            v.check_controller_source(host, host, mode, False)
            v.check_controller_source(host, v.FINAL_WORKER, mode, False)
            with self.assertRaises(ValueError):
                v.check_controller_source("unregistered", v.FINAL_WORKER, mode, False)
            with self.assertRaises(ValueError):
                v.check_controller_source(
                    "unregistered", v.UPGRADE_RECEIPT, mode, False
                )
            with self.assertRaises(ValueError):
                v.check_controller_source(host, v.UPGRADE_RECEIPT, mode, True)
        v.check_controller_source(host, v.UPGRADE_RECEIPT, "upgrade12", False)
        with self.assertRaises(ValueError):
            v.check_controller_source(host, v.UPGRADE_RECEIPT, "cooling", False)


class Meters(unittest.TestCase):
    def test_three_follower_parity_and_neg_eps(self):
        rng = np.random.default_rng(6893)
        for n in (1, 2, 3, 6, 23, 24, 25):
            base = rng.uniform(0, 5, size=(6, n))
            flex = 1.2 * rng.random(base.shape) * base
            flex[0, 0] = base[0, 0] = -5e-8
            flex[1, -1] = -1e-7
            flex[2, 0] = 0
            active = np.arange(6) != 2
            room = np.linspace(0, 2, 6)
            rates = rng.choice([0.03, 0.10, 0.16], n)
            for w in (0, 1, 2, 3, 4, 5):
                for delay in (True, False):
                    with self.subTest(n=n, window=w, delay_only=delay):
                        behavior = pr.Behavior(window=w, delay_only=delay)
                        args = (base, flex, rates, active, room)
                        expected = pr.schedule(*args, behavior)
                        other = exact_schedule(*map(torch.from_numpy, args), behavior)
                        remaining = (
                            np.minimum(base, flex)
                            * active[:, None]
                            * behavior.eligible_share
                        )
                        plan = compile_plan(rates[None, :], behavior)
                        dense = dense_schedule(
                            base.T, remaining.T, room, plan.indices, np.minimum
                        )
                        for i, result in enumerate(expected):
                            self.assertGreaterEqual(result.min(), -1e-13)
                            np.testing.assert_allclose(
                                result, other[i].numpy(), atol=1e-12, rtol=0
                            )
                            np.testing.assert_allclose(
                                result, dense[i][0].T, atol=1e-12, rtol=0
                            )
                        np.testing.assert_allclose(
                            expected[0].sum(1), base.clip(0).sum(1), atol=1e-12, rtol=0
                        )
                        if n == 1 or w == 0:
                            self.assertEqual(expected[1].sum(), 0.0)

    def test_invalid_meters(self):
        for invalid in (-0.1, np.inf, np.nan):
            args = (
                np.array([[invalid, 1.0]]),
                np.ones((1, 2)),
                np.array([1.0, 0.1]),
                np.ones(1),
                np.ones(1),
            )
            with self.assertRaises(ValueError):
                pr.schedule(*args)
            with self.assertRaises(ValueError):
                exact_schedule(*map(torch.from_numpy, args))
        with self.assertRaises(ValueError):
            pr.Behavior(window=-1)

    def test_independent_whole_day_lp(self):
        rng = np.random.default_rng(131)
        for n in (2, 7, 23, 24, 25):
            b = rng.uniform(0, 5, (8, n))
            f = np.minimum(b, rng.uniform(0, 2, b.shape))
            for delay in (False, True):
                args = (
                    b,
                    f,
                    rng.uniform(0.02, 0.16, n),
                    rng.random(len(b)) > 0.2,
                    rng.random(len(b)),
                    pr.Behavior(delay_only=delay),
                )
                use, outbound, early, benefit = pr.schedule(*args, details=True)
                reserved = transport(*args, pooled=False)
                np.testing.assert_allclose(reserved[0], use, atol=1e-9, rtol=0.0)
                np.testing.assert_allclose(reserved[1], outbound, atol=1e-9, rtol=0.0)
                self.assertAlmostEqual(benefit, reserved[3], places=9)
                self.assertLessEqual(benefit, transport(*args, pooled=True)[3] + 1e-9)
                if delay:
                    self.assertEqual(early, 0.0)

    def test_flat_root_interval(self):
        self.assertAlmostEqual(
            pr.calibrate(np.array([-0.1, 0.4]), [1, 1], 0.1, 0.05, 0.15), -0.05
        )
        for target in (-0.2, 0.5, np.nan):
            with self.assertRaises(ValueError):
                pr.calibrate([1, 2], [2, 2], target, 0, 0.2)
        with self.assertRaises(ValueError):
            pr.calibrate([1, 2], [0, 0], 0.1, 0, 0.2)

    def test_both_screens_fallback_on_short_position(self):
        q = np.full(25, 0.1)
        load = np.ones((1, len(q)))
        config = dict(
            flat=0.10, bounds=(0.035, 0.225), base={p: 0.1 for p in pr.CANDIDATES}
        )
        results = pr.choose_tariffs(
            q,
            np.full(25, -0.05),
            np.full(25, 0.50),
            load,
            load,
            np.array([True]),
            np.ones(1),
            config,
            0.1,
        )
        for name in ("optimized", "no_peak"):
            rates, alpha, beta, fallback = results[name]
            np.testing.assert_array_equal(rates, np.full(25, 0.10))
            self.assertEqual((alpha, beta, fallback), (0.0, 0.0, True))

    def test_incremental_tariff_screen_on_peak_day(self):
        # A synthetic high-cost day with loss-making flat and an improving shift.
        b = np.array([[0.0, 1.0, 3.0, 0.0]])
        q = b[0]
        da = np.array([0.2, 0.2, 0.5, 0.2])
        config = dict(
            flat=0.1, bounds=(0.05, 0.2), base={pair: 0.1 for pair in pr.CANDIDATES}
        )
        args = q, da, da, b, b, np.array([True]), np.ones(1), config, 1.0
        self.assertTrue(pr.choose_tariffs(*args, screen="absolute")["optimized"][-1])
        rates, _, _, fallback = pr.choose_tariffs(*args, screen="relative")["optimized"]
        self.assertFalse(fallback)
        use, _ = pr.schedule(b, b, rates, np.array([True]), np.ones(1))
        self.assertLess(use.max(), b.max())
        # Recorded peak days. Never assume that an incremental test must shift a load.
        frame = pd.read_csv("outputs/validation/retail_daily.csv")
        day = frame[frame.date == "2018-08-29"].set_index("policy")
        self.assertTrue(day.at["WW", "fallback"])
        self.assertFalse(day.at["relative_WW", "fallback"])


class Bilevel(unittest.TestCase):
    @staticmethod
    def responses(n=24):
        b = torch.ones((1, n), dtype=DT)
        f = torch.zeros_like(b)
        f[0, n // 2] = 0.4
        base, curves = response_curves(
            b,
            f,
            torch.tensor([3.6], dtype=DT),
            torch.ones(1, dtype=torch.bool),
            torch.zeros(1, dtype=torch.long),
            1,
        )
        return wet_responses(base, curves)

    def test_soft_response_tie_convergence(self):
        soft, exact = self.responses()
        r = torch.full((1, 24), 0.10, dtype=DT)
        r[0, 11] = r[0, 13] = 0.03
        expected = exact(r)
        self.assertAlmostEqual(expected[0, 11].item(), 1.3)
        self.assertAlmostEqual(expected[0, 12].item(), 0.7)
        torch.testing.assert_close(soft(r, 1e-6), expected, atol=1e-10, rtol=0.0)
        # Near a single profitable threshold, increasing the origin price
        # should reduce origin load both in the surrogate and across the step.
        r[0, 11], r[0, 13] = 0.0974999, 0.1
        r.requires_grad_()
        (gradient,) = torch.autograd.grad(soft(r, 1e-3)[0, 12], r)
        change = torch.zeros_like(r)
        change[0, 12] = 1e-4
        finite = (exact(r + change) - exact(r - change))[0, 12]
        self.assertLess(finite, 0.0)
        self.assertLess(gradient[0, 12], 0.0)

    def test_revenue_clearing_float64_stability(self):
        soft, exact = self.responses(5)
        target = torch.tensor([0.2], dtype=DT)
        for difference in (0.0, 1e-13, 1e-12, 1.000005e-12, 1e-11, 0.07, 0.20):
            raw = torch.tensor([[0.0, 0.0, 0.0025 + difference, 0.0, 0.001]], dtype=DT)
            r = clear_exact_tariff(raw, target, 0.02, 0.08, exact)
            self.assertTrue((r >= 0.02).all() and (r <= 0.08).all())
            torch.testing.assert_close(
                (r * exact(r)).sum(1), target, rtol=0.0, atol=1e-8
            )
        with self.assertRaises(ValueError):
            clear_exact_tariff(raw, target * 10, 0.02, 0.08, exact)
        s1, e1 = self.responses(1)
        z = torch.ones((1, 1), dtype=DT)
        torch.testing.assert_close(e1(z), s1(z, 1e-5))

    def test_2r2c_riccati_reverse_cycle_sign(self):
        homes = pd.DataFrame(
            [
                dict(
                    R_oa=4.0,
                    R_am=1.0,
                    C_air=4.0,
                    C_mass=10.0,
                    setpoint_c=22.0,
                    gain_kw=0.25,
                    P_rated=12.0,
                    cop_slope=0.03,
                    opposite_electric_share=1.0,
                )
            ]
        )
        p = thermal.actuator_coefficients(homes, torch.device("cpu"))
        value = torch.zeros((5, 1), dtype=DT)
        for sign in (+1, -1):
            for degrees, offset in ((32.0, 1.25), (-5.0, -1.25)):
                outside = torch.tensor(degrees, dtype=DT)
                commands = []
                for rate in (0.005, 0.015, 0.08):
                    _, gain = thermal.riccati_step(value, p, outside, rate, sign)
                    q = thermal.planned_command(gain, offset, 0.0)
                    commands.append(abs(q.item()))
                    free, _ = thermal.free_step(offset, 0.0, outside, p)

                    def objective(command):
                        x = torch.tensor(command, dtype=DT)
                        comfort = (
                            thermal.COMFORT_COST * (free + p[thermal.HEAT_AIR] * x) ** 2
                        )
                        return (
                            comfort
                            + rate * thermal.electricity(x, outside, p, sign)
                            + 0.002 * x * x
                        ).item()

                    minimum = minimize_scalar(
                        objective, bounds=(-12.0, 12.0), method="bounded"
                    )
                    self.assertLessEqual(objective(q.item()), minimum.fun + 1e-10)
                self.assertGreater(commands[0], commands[-1])
                self.assertTrue(np.all(np.diff(commands) <= 1e-12))


class Accounts(unittest.TestCase):
    def test_negative_spread_and_zero_meter(self):
        self.assertAlmostEqual(pr.settlement(10, 8, 0.03, 0.1), 0.1)
        self.assertAlmostEqual(pr.settlement(10, 8, 0.03, -0.1), 0.5)
        self.assertEqual(bill_change(0.0, 0.0), 0.0)
        self.assertTrue(np.isnan(bill_change(1.0, 0.0)))
        net, rebate = pr.protected_bill(2.0, 0.0, 0.02)
        self.assertEqual((net, rebate), (0.0, 2.0))

    def test_turnover_fee_once(self):
        p = pd.DataFrame(
            dict(combined=[100.0, 100.0], zone_load_mw=[92.0, 100.0]),
            index=pd.date_range("2026-01-03 05:00", freq="h", tz="UTC", periods=2),
        )
        q = p.combined + np.array([1.0, -1.0])
        da, rt = q * 0 + 10, q * 0 + [30, 20]
        row = daily_outcomes(p, q, da, rt).iloc[0]
        self.assertEqual(row.gross_saving, 10)
        self.assertEqual(row.transaction_cost, 1)
        self.assertEqual(row.net_saving, 9)
        with self.assertRaises(ValueError):
            daily_outcomes(p, q + 1, da, rt)

    def test_projection_gradients(self):
        mask = torch.ones((1, 4), dtype=torch.bool)
        q = torch.ones_like(mask, dtype=DT)
        a = torch.tensor([[0.02, -0.02, 0.04, -0.02]], dtype=DT, requires_grad=True)
        self.assertTrue(
            torch.autograd.gradcheck(lambda x: projected_delta(q, x, mask), a)
        )
        with self.assertWarns(RuntimeWarning):
            saturated = projected_delta(q, a.sign().requires_grad_(), mask)
        self.assertAlmostEqual(saturated.sum().item(), 0.0)
        torch.testing.assert_close(saturated.abs(), q * 0.15)
        with self.assertRaises(ValueError):
            projected_delta(q * 0, a, mask)
        with self.assertRaises(ValueError):
            projected_delta(q, a, mask.float())


if __name__ == "__main__":
    unittest.main()
