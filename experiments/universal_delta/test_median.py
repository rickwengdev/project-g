import itertools
import math
import unittest

import numpy as np

from . import median


class TestIntervals(unittest.TestCase):
    def test_cost(self):
        rng = np.random.default_rng(423)
        for n in range(1, 11):
            samples = rng.normal(size=(49, n))
            samples[:, 0] -= 1.0
            r = median.solve(samples)
            for d in [r["projection"], r["median"], rng.normal(size=n)]:
                corners = np.array(
                    list(itertools.product(*zip(r["lower"], r["upper"], strict=True)))
                )
                worst = np.min((corners**2 - (corners - d) ** 2).sum(1))
                self.assertAlmostEqual(worst, median.support(d, r["lower"], r["upper"]))
                self.assertGreaterEqual(r["gain"] + 1.0e-10, worst)
            self.assertAlmostEqual(float(r["projection"] @ r["projection"]), r["gain"])

    def test_sign_levels(self):
        for n in range(1, 128):
            i = median.rank(n, 4)
            achieved = 8 * sum(math.comb(n, j) for j in range(i)) / 2**n
            self.assertLessEqual(achieved, 0.05)
            self.assertGreater(achieved + 8 * math.comb(n, i) / 2**n, 0.05)
        self.assertEqual(median.rank(7, 4), 0)
        self.assertEqual(median.rank(8, 4), 1)
        self.assertEqual(median.rank(16, 4), 3)

    def test_zero(self):
        r = median.solve(np.ones((4, 4)))
        self.assertEqual(r["rank"], 0)
        self.assertEqual(np.linalg.norm(r["certified"]), 0.0)
        r = median.solve(np.ones((8, 4)))
        self.assertGreater(r["bound"], 0.0)
