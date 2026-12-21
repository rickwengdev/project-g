import unittest

import numpy as np
from scipy.optimize import minimize

from . import trust


class TestTrust(unittest.TestCase):
    def test_scalar(self):
        d = trust.solve([[1]], [[3]], [[[2]]], [[0]], 0.09)
        self.assertAlmostEqual(float(d.delta[0]), 0.3, places=6)
        self.assertAlmostEqual(d.lower, 0.855, places=5)
        self.assertAlmostEqual(d.lower, d.upper, places=5)
        self.assertTrue(d.multipliers[0] > 0)

    def test_inactive(self):
        v = trust.solve([[1]], [[1], [2]], [[[2]]], [[0]], 5)
        self.assertAlmostEqual(float(v.delta[0]), 1.0, places=5)
        self.assertAlmostEqual(v.multipliers[0], 0.0, places=5)
        self.assertRaises(ValueError, trust.solve, [[1]], [[1]], [[[-1]]], [[0]], 1)

    def test_psd(self):
        r = trust.solve([[1]], [[10]], [[[0]]], [[-1]], 1.0)
        self.assertAlmostEqual(float(r.delta[0]), 1.0, places=5)
        self.assertAlmostEqual(r.lower, r.upper, places=5)
        z = trust.solve([[1]], [[-1], [2]], [[[1]]], [[0]], 1.0)
        np.testing.assert_allclose(z.delta, [0], atol=1.0e-6)

    def test_restricted(self):
        rng = np.random.default_rng(365)
        for _ in range(20):
            x = rng.normal(size=(3, 6, 3))
            h = x.transpose(0, 2, 1) @ x + 0.1 * np.eye(3)
            y = rng.normal(size=(2, 7, 3))
            b = y.transpose(0, 2, 1) @ y
            a = rng.normal(size=(2, 3))
            g = rng.normal(size=(3, 3))
            v = trust.solve(h, g, b, a, 0.08)

            def check(z, h=h, g=g, b=b, a=a):
                return np.r_[
                    trust.utility(z[:3], h, g) - z[3], trust.utility(z[:3], b, a) + 0.08
                ]

            r = minimize(
                lambda z: -z[-1],
                np.zeros(4),
                method="SLSQP",
                constraints={"type": "ineq", "fun": check},
                options={"maxiter": 300, "ftol": 1.0e-12},
            )
            self.assertLess(max(-check(r.x)), 1.0e-6)
            self.assertAlmostEqual(v.lower, -r.fun, places=5)
            self.assertAlmostEqual(v.lower, v.upper, places=5)
            self.assertGreaterEqual(min(v.slack), -1.0e-8)

    def test_layer_equation(self):
        rng = np.random.default_rng(16)
        x = rng.normal(size=(4, 8, 3))
        e = rng.normal(size=(4, 8, 5))
        h, g = trust.constraints(x, e, 5)
        d = rng.normal(size=(3, 5))
        exact = 1.0 - np.sum((e - x @ d) ** 2, axis=(1, 2)) / np.sum(e**2, axis=(1, 2))
        np.testing.assert_allclose(trust.utility(d.ravel(), h, g), exact, atol=1.0e-9)
