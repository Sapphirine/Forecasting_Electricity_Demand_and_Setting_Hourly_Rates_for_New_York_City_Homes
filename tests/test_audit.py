"""Independent small fixtures for rejected joins, time gates, and portfolio risk."""

import unittest

import numpy as np
import pandas as pd

from src import validate_alignment as alignment
from src.market_clock import TZ
from src.regional_controls import FRICTION, scenario_order, spread_order
from src.residential_contest import build_period, inputs
from src.season_tests import rebound


class AuditTests(unittest.TestCase):
    def test_changed_field_keeps_partition_row_count(self):
        idx = pd.date_range(
            "2018-07-01", periods=4, freq="h", tz="UTC", name="timestamp_utc"
        )
        context = pd.DataFrame({"da_usd_mwh": [1.0, -3.0, 2.0, 0.0]}, index=idx)
        homes = pd.DataFrame(
            {"timestamp_utc": idx, "household_id": 5, "baseline_kwh": 1.0}
        )
        part = homes.join(context, on="timestamp_utc")
        alignment.check_panel(part.iloc[::-1], homes, context)
        for field in ("baseline_kwh", "household_id", "da_usd_mwh"):
            changed = part.copy()
            changed.loc[0, field] += 1
            with self.assertRaises(AssertionError):
                alignment.check_panel(changed, homes, context)
        with self.assertRaises(ValueError):
            alignment.check_panel(pd.concat([part, part]), homes, context)

    def test_integral_uses_signed_duration(self):
        idx = pd.date_range("2018-01-01", periods=8760, freq="h", tz=TZ).tz_convert(
            "UTC"
        )
        first = idx[0]
        end = idx[-1] + pd.Timedelta(hours=1)
        t = [
            first,
            first + pd.Timedelta(minutes=15),
            first + pd.Timedelta(minutes=50),
            end,
        ]
        data = pd.DataFrame(
            dict(
                timestamp_utc=t[:-1],
                interval_end_utc=t[1:],
                duration_seconds=pd.DatetimeIndex(t)
                .to_series()
                .diff()
                .dt.total_seconds()
                .values[1:],
                price=[-10.0, 35.0, 48.0],
            )
        )
        observed = alignment.source_integral(data, "price")
        self.assertAlmostEqual(observed.iloc[0], (-10 * 15 + 35 * 35 + 48 * 10) / 60)
        np.testing.assert_allclose(observed.iloc[1:], 48.0)
        for key in ("duration_seconds", "price"):
            changed = data.copy()
            changed.loc[1, key] = np.nan if key == "price" else 2101
            with self.assertRaises(ValueError):
                alignment.source_integral(changed, "price")

    def test_legacy_comparison_requires_opt_in(self):
        f = inputs("primary100").loc["2018-07-15":"2018-07-31"].copy()
        day = f.index.tz_convert(TZ).day == 29
        gate = f.loc[day, "decision_utc"].iloc[0]
        changed = f.copy()
        changed.loc[gate - pd.Timedelta(hours=1) :, "actual"] += 3300
        strict, _ = build_period(f, False)
        perturbed, _ = build_period(changed, False)
        old, _ = build_period(changed, False, strict_cutoff=False)
        for model, frame in strict.items():
            pd.testing.assert_frame_equal(frame.loc[day], perturbed[model].loc[day])
        self.assertGreater(
            (
                old["history"].loc[day, "load_latest_3h"]
                - strict["history"].loc[day, "load_latest_3h"]
            ).min(),
            900,
        )

    def test_ramp_includes_only_observable_midnights(self):
        idx = pd.date_range(
            "2018-11-03", "2018-11-05", tz=TZ, freq="h", inclusive="left"
        ).tz_convert("UTC")
        baseline = pd.Series(1.0, index=idx)
        baseline.loc[idx.tz_convert(TZ).hour == 12] = 20.0
        load = baseline.copy()
        load.iloc[24:] += 7.0
        load.iloc[11] += 10.0
        observed = rebound(load, baseline)
        self.assertEqual(len(idx), 49)
        np.testing.assert_array_equal(observed, [0.0, 7.0])
        with self.assertRaises(ValueError):
            rebound(load.drop(idx[1]), baseline.drop(idx[1]))

    def test_risk_price_dominates_positive_average_spread(self):
        # Twenty equiprobable paths. The worst path accounts for exactly the 5% tail.
        paths = np.zeros((20, 2))
        paths[:, 1] = 12.0
        paths[-1, 1] = -100.0
        base = np.array([10.0, 10.0])
        self.assertGreater(paths.mean(0)[1], FRICTION)
        np.testing.assert_allclose(spread_order(base, paths.mean(0)), [9.5, 10.5])
        np.testing.assert_allclose(scenario_order(base, paths, 0.15), base)
        for prices in (np.zeros((20, 2)), np.full((20, 2), -100.0)):
            np.testing.assert_allclose(scenario_order(base, prices), base)
        for prices in (np.empty((0, 2)), np.array([[1.0, np.inf]])):
            with self.assertRaises(ValueError):
                scenario_order(base, prices)


if __name__ == "__main__":
    unittest.main()
