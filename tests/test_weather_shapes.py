"""Clock, feature integrity and independent economic checks for the shape controls."""

import unittest

import numpy as np
import pandas as pd

from src.market_clock import OUT, TZ
from src.weather_shapes import categories, temperature_terms, same_hour


class WeatherShapes(unittest.TestCase):
    def test_temperature_terms_use_only_their_own_hour(self):
        idx = pd.date_range("2018-01-01", periods=30, tz=TZ, freq="h")
        _, h, m = categories(idx)
        temps = np.arange(len(h), dtype=float) - 4
        for method in ("cubic", "spline"):
            start = temperature_terms(temps, h, m, method)
            change = temps.copy()
            change[20:] = 48
            end = temperature_terms(change, h, m, method)
            self.assertTrue(np.isfinite(end).all())
            np.testing.assert_array_equal(start[:20], end[:20])
            self.assertGreater(np.max(abs(start[20:] - end[20:])), 0.1)
        arr = temperature_terms(temps, h, m, "cubic")
        np.testing.assert_allclose(arr[:, 0] ** 3, arr[:, 2], atol=1e-14)
        np.testing.assert_allclose(arr[:, 3:27], h * arr[:, :1])
        np.testing.assert_allclose(arr[:, 27:39], m * arr[:, :1])

    def test_clock_fold_and_missing_spring_hour(self):
        for date in ("2018-11-01", "2018-03-08"):
            idx = pd.date_range(date, periods=200, tz=TZ, freq="h").tz_convert("UTC")
            y = pd.Series(np.arange(len(idx), dtype=float), index=idx)
            gate = pd.Series(idx - pd.Timedelta(hours=22), index=idx)
            same = same_hour(y, gate, 2)
            t = idx.tz_convert(TZ).tz_localize(None)
            if date.endswith("11-01"):
                self.assertEqual(
                    same[t == "2018-11-06 01:00"].item(),
                    y[t == "2018-11-04 01:00"].mean(),
                )
                self.assertNotEqual(
                    same[t == "2018-11-05 01:00"].item(),
                    y.shift(48)[t == "2018-11-05 01:00"].item(),
                )
            else:
                self.assertEqual(
                    same[t == "2018-03-13 02:00"].item(),
                    y.shift(48)[t == "2018-03-13 02:00"].item(),
                )
            with self.assertRaises(ValueError):
                same_hour(y, pd.Series(idx - pd.Timedelta(hours=47), index=idx), 2)

    def test_matched_hours_cost_and_common_penalty(self):
        folder = OUT / "weather_models"
        summary = pd.read_csv(folder / "scores.csv")
        choices = pd.read_csv(folder / "tuning.csv")
        pairs = pd.read_csv(folder / "pairs.csv")
        for name, n in [("resstock", 4417), ("manhattan", 7328)]:
            df = pd.read_parquet(folder / (name + ".parquet"))
            self.assertEqual(len(df), n)
            self.assertTrue((df.fit_end_utc < df.decision_utc).all())
            alpha = (
                choices[choices.study == name]
                .groupby("alpha")
                .validation_mae.mean()
                .idxmin()
            )
            for rule, suffix in (
                ("shared", "_shared"),
                ("selected", ""),
                ("published_penalty", "_published_penalty"),
            ):
                arm = summary.query("study==@name and tuning==@rule").set_index("model")
                if rule == "shared":
                    self.assertTrue((arm.alpha == alpha).all())
                for pair in pairs.query("study==@name and tuning==@rule").itertuples():
                    first, second = df[pair.first + suffix], df[pair.second + suffix]
                    gain = (second - first) @ (df.rt_usd_mwh - df.da_usd_mwh) / 1000
                    self.assertAlmostEqual(gain, pair.purchase_usd, places=7)
                    self.assertAlmostEqual(
                        arm.at[pair.first, "cost_usd"]
                        - arm.at[pair.second, "cost_usd"],
                        gain,
                        places=7,
                    )
                    self.assertAlmostEqual(
                        (
                            abs(first - df.actual_kwh) - abs(second - df.actual_kwh)
                        ).mean(),
                        pair.mae_cut_kwh,
                        places=10,
                    )
            if name == "resstock":
                np.testing.assert_allclose(
                    df.original_weather_published_penalty,
                    pd.read_parquet(OUT / "nested/100/orders.parquet").weather_kwh,
                    atol=1e-7,
                )
