"""Control the information flow and individual bill accounting in the new experiments."""

from pathlib import Path
import unittest

import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits

from src import forecast as fc
from src.balanced_tariff import balanced_shape, clear, choose, DEFER
from src.measured_validation import offdiagonal
from src.mfred_hierarchy_scaling import ridge_predictions
from src.model_audit import per_hour
from src.order_controls import inputs, TARGET
from src.pricing import schedule
from src.transport import transport

ROOT = Path(__file__).resolve().parents[1]


class PostedPrices(unittest.TestCase):
    def test_protected_net_revenue_bounded_invariant(self):
        rng = np.random.default_rng(101)
        for h in [23, 24, 25]:
            b = rng.uniform(0.02, 2.8, (28, h))
            b[0] = 0
            w = b * rng.uniform(size=b.shape)
            part = np.arange(len(b)) % 3 != 0
            room = np.linspace(0, 0.5, len(b))
            for shape in (rng.normal(size=h), np.zeros(h), np.r_[1, np.zeros(h - 1)]):
                delta, _ = balanced_shape(shape, 0.04, (0.014, 0.09))
                loads, _, early, benefit = schedule(
                    b, w, delta, part, room, DEFER, details=True
                )
                self.assertEqual(early, 0)
                rates, a = clear(delta, loads, 0.04)
                self.assertGreaterEqual(rates.min(), 0.014 - 1e-12)
                self.assertLessEqual(rates.max(), 0.09 + 1e-12)
                np.testing.assert_allclose(rates - delta, a)
                check = schedule(b, w, rates, part, room, DEFER)[0]
                np.testing.assert_allclose(check, loads)
                objective = transport(b, w, rates, part, room, DEFER, pooled=False)[-1]
                self.assertAlmostEqual(benefit, objective, places=9)
                self.assertAlmostEqual(
                    np.minimum(loads @ rates, 1.02 * 0.04 * b.sum(1)).sum(),
                    0.04 * b.sum(),
                    places=10,
                )

    def test_delay_never_spends_future_requests(self):
        rng = np.random.default_rng(52)
        b = np.ones((10, 25))
        w = rng.uniform(size=b.shape)
        p = rng.uniform(size=25)
        args = (p, np.ones(10), rng.random(10), DEFER)
        for reserve in [False, True]:
            deliveries, _ = schedule(b, w, *args, reserve_both=reserve)
            self.assertTrue(np.all((deliveries - b).cumsum(1) < 1e-9))
            for cutoff in (1, 16, 24):
                changed = w.copy()
                changed[:, cutoff:] = 0
                outcome, _ = schedule(b, changed, *args, reserve_both=reserve)
                np.testing.assert_array_equal(
                    deliveries[:, :cutoff], outcome[:, :cutoff]
                )

    def test_tariff_invalid_or_infeasible(self):
        for shape in ([], [np.nan], [[1]]):
            with self.assertRaises(ValueError):
                balanced_shape(shape, 0.05, (0.03, 0.1))
        for quantity in (np.zeros((2, 1)), np.full((2, 1), -1.0), np.ones((1, 2))):
            with self.assertRaises(ValueError):
                clear([0], quantity, 0.05)
        fallback = [
            dict(cost=0, peak=3, feasible=True),
            dict(cost=-2, peak=0, feasible=False),
        ]
        self.assertEqual(choose(fallback, 1), 0)
        with self.assertRaises(ValueError):
            choose(fallback, -0.1)


class Estimation(unittest.TestCase):
    def test_residual_cross_products_ignore_variance_terms(self):
        x = np.random.default_rng(33).normal(size=(300, 4))
        x[:, 1] += x[:, 3]
        x[:, 0] *= 23
        cov, rate = offdiagonal(x)
        z = (x - x.mean(0)) / x.std(0)
        terms = []
        for k in range(4):
            for j in range(k):
                v = z[:, k] * z[:, j]
                terms.append([v.var(ddof=1) / len(v), v.mean() ** 2])
        numerator, denominator = np.sum(terms, axis=0)
        self.assertAlmostEqual(rate, numerator / denominator, places=12)
        np.testing.assert_allclose(np.diag(cov), x.var(0), rtol=1e-11)
        with self.assertRaises(ValueError):
            offdiagonal(np.ones((3, 4)))

    def test_svd_ridge_with_redundant_calendar(self):
        rng = np.random.default_rng(38)
        x = rng.standard_normal((100, 4))
        x = np.c_[x, x[:, 1], x[:, 1] + x[:, 2], np.ones(100)]
        y = rng.uniform(10, 20, 100)
        pred = ridge_predictions(x, y, np.arange(75), np.arange(75, 100), [1, 100])
        z = StandardScaler().fit(x[:75]).transform(x)
        for i, alpha in enumerate([1, 100]):
            other = Ridge(alpha=alpha).fit(z[:75], y[:75]).predict(z[75:])
            np.testing.assert_allclose(pred[:, i], other, atol=1e-10, rtol=0)
        with self.assertRaises(ValueError):
            ridge_predictions(x, y, np.arange(75), np.arange(75, 100), [0])

    def test_refitted_model_excludes_unreleased_rows(self):
        f = inputs()
        last = pd.Timestamp("2018-07-02", tz=fc.TZ)
        f = f.loc[f.index < last].copy()
        mask = f.index >= fc.TEST
        gate = f.loc[mask, "decision_utc"].min()
        x = fc.features(f, TARGET, "weather")
        future = f.copy()
        # This also invalidates the 03–04 interval ending at the decision.
        future.loc[
            f.index >= gate - pd.Timedelta(hours=1), [TARGET, "temp_c", "dewpoint_c"]
        ] += 1e4
        future.loc[
            future.assumed_available_utc >= gate,
            ["forecast_temp_c", "forecast_dewpoint_c"],
        ] += 1e4
        changed = fc.features(future, TARGET, "weather")
        with threadpool_limits(limits=1):
            for family, param in [("ridge", 30), ("boosted_trees", 7)]:
                a = fc.replay_model(f, TARGET, family, param, x)
                b = fc.replay_model(future, TARGET, family, param, changed)
                pd.testing.assert_frame_equal(a, b, check_exact=True)
                past = f.copy()
                past.loc[past.index < fc.REFIT_END, TARGET] += 5
                c = fc.replay_model(past, TARGET, family, param, x)
                self.assertGreater(abs(a.prediction - c.prediction).max(), 1)

    def test_separate_hour_feedback_waits_for_release(self):
        df = pd.read_parquet(
            ROOT / "outputs/tsfm/l4_auto/multiscale_predictions/residential.parquet"
        )
        trace = (
            df.loc[df.scale == 100].sort_values("timestamp_utc").reset_index(drop=True)
        )
        altered = trace.copy()
        split = trace[trace.period == "test"].index[0]
        cutoff = trace.cutoff_utc.iloc[split + 24]
        unavailable = trace.timestamp_utc + pd.Timedelta(hours=25) > cutoff
        altered.loc[unavailable, "actual"] += 1000
        a, b = (per_hour(t, 0.05) for t in (trace, altered))
        early = trace.cutoff_utc.iloc[split:].to_numpy() <= cutoff
        np.testing.assert_array_equal(a[early], b[early])
        self.assertTrue((abs(a[~early] - b[~early]) > 1e-4).any())
