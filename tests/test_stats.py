import unittest

import numpy as np

from cortseer.detection import bootstrap_ratio_interval
from cortseer.stats import format_p, format_percent, mcnemar_exact, wilson_interval


class Statistics(unittest.TestCase):

    def test_mcnemar_exact(self):
        a = [1] * 10 + [1] * 5 + [0] * 3
        b = [1] * 10 + [0] * 5 + [0] * 3
        p, a_only, b_only = mcnemar_exact(a, b)
        self.assertEqual((a_only, b_only), (5, 0))
        self.assertAlmostEqual(p, 0.0625)
        self.assertEqual(mcnemar_exact([1, 0], [1, 0])[0], 1.0)
        with self.assertRaises(ValueError):
            mcnemar_exact([1, 0], [1])

    def test_wilson(self):
        low, high = wilson_interval(258, 289)
        self.assertAlmostEqual(100 * low, 85.18, places=2)
        self.assertAlmostEqual(100 * high, 92.34, places=2)
        self.assertEqual(wilson_interval(0, 10)[0], 0.0)
        self.assertTrue(np.isnan(wilson_interval(0, 0)[0]))

    def test_bootstrap_is_reproducible_and_contains_estimate(self):
        detected = np.array([1] * 90 + [0] * 10, dtype=float)
        first = bootstrap_ratio_interval(detected, np.ones_like(detected), 2000, 0)
        second = bootstrap_ratio_interval(detected, np.ones_like(detected), 2000, 0)
        self.assertEqual(first, second)
        self.assertTrue(first[0] < 0.9 < first[1])
        self.assertTrue(0.83 < first[0] < 0.87 and 0.94 < first[1] < 0.97)

    def test_formatting(self):
        self.assertEqual(format_p(0.0004), "P < .001")
        self.assertEqual(format_p(0.19), "P = .19")
        self.assertEqual(format_p(0.0042), "P = .004")
        self.assertEqual(format_p(0.625), "P = .63")
        self.assertEqual(format_p(0.0095), "P = .01")
        self.assertEqual(format_p(1.0), "P > .99")
        self.assertEqual(format_percent(259, 287, (86.8, 93.7)), "90.2% (259/287) [86.8, 93.7]")


if __name__ == "__main__":
    unittest.main()
