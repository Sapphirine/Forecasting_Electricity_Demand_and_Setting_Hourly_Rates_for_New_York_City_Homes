"""Exact integration on differently timed dispatch, demand and meter grids."""

import unittest

import numpy as np
import pandas as pd

from src.interval_sensitivity import segments


class DispatchTests(unittest.TestCase):
    def setUp(self):
        self.origin = pd.Timestamp("2018-11-04T05:00Z")
        self.panel = pd.DataFrame(
            {"rt_usd_mwh": [-5, 10, 10, 10, 5, -5, -5, -5]},
            index=pd.date_range(self.origin, periods=8, freq="15min"),
        )

        def stream(edges, name, values):
            times = self.origin + pd.to_timedelta(edges, unit="s")
            return pd.DataFrame(
                {
                    "timestamp_utc": times[:-1],
                    "interval_end_utc": times[1:],
                    "duration_seconds": np.diff(edges),
                    name: values,
                }
            )

        self.price = stream([-600, 450, 4200, 7300], "rt_usd_mwh", [-20, 10, -5])
        self.load = stream([0, 600, 4050, 7200], "zone_load_mw", [2, 3, 1])

    def test_clock_repeat_and_distinct_changes(self):
        out = segments(self.panel, self.price, self.load)
        self.assertEqual(
            out.duration.tolist(),
            [450, 150, 300, 900, 900, 900, 450, 150, 300, 900, 900, 900],
        )
        self.assertEqual(out.groupby("hour").duration.sum().tolist(), [3600, 3600])
        np.testing.assert_allclose(
            out.groupby("hour")[["flat_share", "zone_share"]].sum(), 1
        )
        self.assertAlmostEqual(out.zone_share.iloc[0], 450 * 2 / 10200)
        self.assertAlmostEqual(out.zone_share.iloc[6], 450 * 3 / 4500)
        self.assertAlmostEqual((out.price * out.flat_share).sum(), 0.00625 - 0.0025)
        self.assertEqual(out.quarter.iloc[-1], 7)

    def test_incomplete_or_overlapping_source(self):
        for frame in (self.price, self.load):
            for offset in [-1, 1]:
                bad = frame.copy()
                bad.loc[1, "timestamp_utc"] += pd.Timedelta(seconds=offset)
                bad.loc[1, "duration_seconds"] -= offset
                with self.assertRaises(ValueError):
                    if frame is self.load:
                        segments(self.panel, self.price, bad)
                    else:
                        segments(self.panel, bad, self.load)
        with self.assertRaises(ValueError):
            segments(self.panel.iloc[1:], self.price, self.load)
        with self.assertRaises(ValueError):
            segments(self.panel, self.price.iloc[:0], self.load)

    def test_catch_price_mismatch_and_missing_load(self):
        self.price.loc[0, "rt_usd_mwh"] = 1
        with self.assertRaises(AssertionError):
            segments(self.panel, self.price, self.load)
        self.load.loc[0, "zone_load_mw"] = 0
        with self.assertRaises(ValueError):
            segments(self.panel, self.price, self.load)
