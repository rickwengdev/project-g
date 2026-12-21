import unittest
from itertools import combinations

import numpy as np

from . import subsets as sub
from . import trust


class TestSubset(unittest.TestCase):
    def test_oracle(self):
        rg = np.random.default_rng(45)
        for n in [3, 9]:
            x = rg.normal(size=(n, 7, 3))
            y = rg.normal(size=(n, 7, 2))
            z = sub.Domain.data(x, y, keep=0.58)
            for _ in range(16):
                d = rg.normal(size=(3, 2))
                de = np.sum((y - x @ d) ** 2, axis=(1, 2)) - z.error
                np.testing.assert_allclose(z.increments(d), de)
                excess = de - z.budget * z.error
                terms = {
                    s: excess[list(s)].sum() for s in combinations(range(n), z.size)
                }
                self.assertAlmostEqual(
                    z.surplus(d), max(terms.values()) / z.error.sum()
                )
                self.assertAlmostEqual(terms[tuple(z.critical(d))], max(terms.values()))
                t = z.radius(d)
                for count in range(z.size, n + 1):
                    for s in combinations(range(n), count):
                        index = list(s)
                        self.assertLessEqual(
                            np.sum((y[index] - x[index] @ (d * t)) ** 2),
                            (1 + z.budget) * z.error[index].sum() + 1.0e-9,
                        )
                if t < 1.0:
                    self.assertGreater(z.surplus(d * (t + 1.0e-7)), 0.0)

    def test_against_exhaustive(self):
        rng = np.random.default_rng(772)
        for j in range(10):
            h = np.stack([np.eye(3), np.diag([1.0, 1.0, 2.0])])
            g = rng.normal(size=(2, 3))
            domains = [
                sub.Domain.data(
                    rng.normal(size=(6, 5, 3)), rng.normal(size=(6, 5, 1)), keep=0.66
                )
                for _ in range(2)
            ]
            values = [
                c.constraint(list(s))
                for c in domains
                for s in combinations(range(6), c.size)
            ]
            b, a, k = map(np.array, zip(*values, strict=True))
            r = trust.solve(h, g, b, a, k)
            d, audit = sub.solve(h, g, domains, rounds=32)
            self.assertLessEqual(audit["lower"], r.upper + 1.0e-7)
            self.assertGreaterEqual(audit["upper"], r.lower - 1.0e-7)
            self.assertLess(audit["gap"], 3.0e-6)
            self.assertLess(max(c.surplus(d) for c in domains), 1.0e-10)

    def test_no_anchors(self):
        with self.assertRaises(ValueError):
            sub.Domain.data(np.eye(3), np.zeros((3, 2)))
        with self.assertRaises(ValueError):
            sub.Domain.data(np.eye(3), np.eye(3), keep=0.0)
