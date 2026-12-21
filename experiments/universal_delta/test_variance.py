import unittest

import numpy as np

from . import variance


class TestVariance(unittest.TestCase):
    def test_diagonal(self):
        F = np.eye(11)
        y = np.linspace(0.75, 1.25, 11)
        M, r = variance.infer(F, y, strength=1.0e5)
        np.testing.assert_allclose(M, np.diag(y), atol=5.0e-6)
        self.assertGreater(np.linalg.eigvalsh(M)[0], 0.0)
        self.assertLess(r["relative_rmse_after"], r["relative_rmse_before"])

    def test_invariance(self):
        rng = np.random.default_rng(35134)
        F = rng.normal(size=(29, 5))
        V = rng.normal(size=(5, 5))
        y = np.sum((F @ V) ** 2, axis=1)
        M, s = variance.infer(F, y, strength=1000)
        self.assertLess(s["relative_rmse_after"], 0.05)
        self.assertAlmostEqual(s["gap"], s["primal"] - s["lower"], places=8)
        a = np.exp(rng.uniform(-2.0, 2.0, size=(len(F), 1)))
        other, _ = variance.infer(F * a, y * a.ravel() ** 2, strength=1000)
        np.testing.assert_allclose(other, M, atol=1.0e-8)

    def test_unobserved(self):
        F = np.eye(4)[:2]
        C, r = variance.infer(F, [1.0, 2.0])
        np.testing.assert_allclose(C[2:, 2:], np.eye(2) * r["scale"])
        self.assertRaises(ValueError, variance.infer, F, [1.0, -1.0])
