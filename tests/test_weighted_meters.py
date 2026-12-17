import unittest

import numpy as np

from src.roster_settlement import expand_meter_kwh


class MeterExpansionTests(unittest.TestCase):
    def test_tied_readings_keep_one_tree_feature(self):
        # Redistribute the same total over three dwelling meters at each hour.
        wh = np.array([[78, 70, 168, 1], [80, 98, 0, 99], [10, 0, 0, 68]])
        expected = np.full(4, 168 * 128.54 / 1000)
        got = expand_meter_kwh([128.54] * 3, wh / 1000)
        np.testing.assert_array_equal(got, expected)

    def test_weight_classes_and_order(self):
        weights = np.array([0.5, 7 / 3, 0.5, 7 / 3])
        loads = np.array([[75, 56], [80, 66], [25, 44], [10, 24]]) / 1000
        actual = expand_meter_kwh(weights, loads)
        np.testing.assert_array_equal(actual, [0.26, 0.26])
        np.testing.assert_array_equal(actual, expand_meter_kwh(weights[::-1], loads[::-1]))

    def test_reject_inferred_meter_rounding(self):
        for weight, meter in [(0, 1), (1, -1), (1, 0.0125), (np.inf, 1), (1, np.nan)]:
            with self.assertRaises(ValueError):
                expand_meter_kwh([weight], [[meter]])
