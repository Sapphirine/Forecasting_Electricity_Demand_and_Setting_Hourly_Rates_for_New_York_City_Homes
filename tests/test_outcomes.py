"""Peak accounting on adversarial price-response examples."""

import unittest

import numpy as np

from src.retail_outcomes import compare_load


class PeakTests(unittest.TestCase):
    def test_same_time_and_new_peak(self):
        # Moving a job onto an old peak raises that peak without changing its time.
        old = [4, 3, 5, 3, 5]
        revised = np.array([old, [3, 3, 6, 3, 5], [6, 3, 4, 3, 4], [4, 3, 4, 3, 6]]).T
        d = compare_load(old, revised)
        self.assertEqual(d.higher.tolist(), [False, True, True, True])
        self.assertEqual(d.different.tolist(), [False, False, True, False])
        self.assertEqual(d.off_peak_kw.tolist(), [0, 0, 2, 0])
        self.assertEqual(d.rebound_kw_h.tolist(), [0] * 4)
        self.assertEqual(d.cut_kw.tolist(), [0, -1, -1, -1])

    def test_midnight_and_flat_plateau(self):
        old = [4, 3, 5, 3, 5]
        day = compare_load(old, np.array([[6, 3, 4, 3, 4]]).T, (4, np.array([2])))
        self.assertEqual(day.rebound_kw_h.item(), 4)
        self.assertEqual(day.ramp_kw_h.item(), 4)
        flat = compare_load([5] * 25, np.array([[5] * 25]).T)
        self.assertEqual(flat.rebound_kw_h.item(), 0)
        self.assertFalse(flat.different.item())
        self.assertEqual(flat.cut_kw.item(), 0)

    def test_malformed(self):
        with self.assertRaises(ValueError):
            compare_load([0, 1], np.ones((3, 2)))
        with self.assertRaises(ValueError):
            compare_load([0, 1], np.full((2, 1), np.nan))
        with self.assertRaises(ValueError):
            compare_load([0, 1], np.ones((2, 1)), (0, np.ones(2)))
