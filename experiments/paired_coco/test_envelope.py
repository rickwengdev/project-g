import itertools
import unittest

import numpy as np

from . import envelope as env


class TestEnvelope(unittest.TestCase):
    def test_exhaustive(self):
        rng = np.random.default_rng(357)
        choices = np.array(list(itertools.product(range(4), repeat=5)))
        orders = np.array(list(itertools.permutations(range(5))))
        for _ in range(30):
            p, q = rng.random((2, 4, 5)) * 100
            a = env.bounds(p, q)
            v = (q - p)[choices, np.arange(5)].mean(1)
            np.testing.assert_allclose(a["by_class"], [v.min(), v.max()])
            for tag, expected in [
                ("lower_witness", v.min()),
                ("upper_witness", v.max()),
            ]:
                self.assertAlmostEqual((q - p)[a[tag], np.arange(5)].mean(), expected)
            prices = env.counts(a["risk"], a["original"], orders)
            best = env.counts(
                a["risk"], a["original"], np.argsort(-np.array(a["risk"]))
            )
            self.assertEqual(prices.min(), best[0])
            for t in [0, 1, 3, 9, 13]:
                j = prices[t]
                for r in range(6):
                    feasible = (choices[:, orders[t, :r]] == 0).all(1)
                    self.assertEqual(
                        bool(np.min(v[feasible] * np.sign(a["original"])) > 1.0e-8),
                        r >= j,
                    )

    def test_shared(self):
        x = np.eye(4)
        b = env.bounds(x, x + 0.1)
        self.assertTrue(b["sign_stable"])
        self.assertLess(b["independent"][0], 0.0)
        self.assertAlmostEqual(b["by_class"][0], 0.1)

    def test_xywh(self):
        a = np.array([[1.0, 2.0, 4.0, 6.0, 7.0, 0.0]])
        b = np.array([[3.0, 5.0, 6.0, 8.0, 7.0, 0.0]])
        for mask in env.BITS:
            v = env.make_subset(a, b, mask)
            np.testing.assert_array_equal(v[:, 4:], a[:, 4:])
            for j in range(2):
                src = b if mask[j] else a
                self.assertAlmostEqual(
                    v[0, j] + 0.5 * v[0, j + 2], src[0, j] + 0.5 * src[0, j + 2]
                )
                self.assertEqual(v[0, j + 2], (b if mask[j + 2] else a)[0, j + 2])
