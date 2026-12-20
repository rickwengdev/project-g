"""Analytical cases, independent robust objective optimizer, and application checks."""

import unittest

import numpy as np
from scipy.optimize import minimize

from .affine import fold
from .solver import solve


class Delta(unittest.TestCase):
    def test_scalar(self):
        for sign in (-1.0, 1.0):
            s = solve([[1.0]], sign * np.array([[0.8], [0.6], [0.9]]))
            np.testing.assert_allclose(s.delta, [0.6 * sign])
            self.assertAlmostEqual(s.bound, 0.18)
            self.assertAlmostEqual(s.worst_input_gain, 0.18)

    def test_no_identifiable_direction(self):
        for r in ([[0.0]], [[0.2], [-0.1]], [[0.2], [0.0]]):
            s = solve([[1.0]], r)
            self.assertEqual(s.factor, 0.0)
            np.testing.assert_array_equal(s.delta, [0.0])

    def test_normal_equations(self):
        a = np.array([[1.0, 2.0], [3.0, 0.0], [1.0, -4.0]])
        y = np.array([0.1, 2.0, -0.5])
        s = solve(a, [y])
        np.testing.assert_allclose(s.delta, np.linalg.lstsq(a, y, rcond=None)[0])
        self.assertEqual(s.factor, 1.0)

    def test_reparameterization(self):
        rng = np.random.default_rng(61)
        j = rng.normal(size=(21, 4))
        r = rng.normal(size=(1, 21)) + rng.normal(scale=0.03, size=(6, 21))
        basis = rng.normal(size=(4, 4)) + 3 * np.eye(4)
        a = solve(j, r)
        b = solve(j @ basis, r)
        np.testing.assert_allclose(a.delta, basis @ b.delta, rtol=1e-10, atol=1e-10)
        self.assertAlmostEqual(a.bound, b.bound)

    def test_minimax(self):
        rng = np.random.default_rng(610)
        for i in range(12):
            j = rng.normal(size=(25, 3))
            y = rng.normal(size=(1, 25)) + rng.normal(scale=0.01, size=(7, 25))
            weights = rng.uniform(0.1, 1, 25)
            s = solve(j, y, weights=weights, damping=0.03)
            g = (y[0] * weights) @ j / weights.sum()
            h = j.T @ (weights[:, None] * j) / weights.sum() + 0.03 * np.eye(3)

            def objective(d, g=g, h=h, rho=s.radius):
                return 0.5 * d @ h @ d - g @ d + rho * np.sqrt(max(0, d @ h @ d))

            res = minimize(
                objective,
                np.ones(3),
                method="Powell",
                options={"ftol": 1.0e-12, "xtol": 1.0e-10},
            )
            self.assertTrue(res.success)
            self.assertAlmostEqual(-res.fun, s.bound, places=8)
            self.assertAlmostEqual(-objective(s.delta), s.bound, places=10)

    def test_reject_invalid(self):
        for j, y in [
            ([[0]], [[3.0]]),
            ([[1, 1]], [[0.2]]),
            ([[np.nan]], [[0.4]]),
            ([[1]], [[np.inf]]),
        ]:
            with self.assertRaises(ValueError):
                solve(j, y)
        np.testing.assert_allclose(
            solve([[1, 1]], [[1]], damping=1).delta, [1 / 3, 1 / 3]
        )

    def test_generic_affine(self):
        rng = np.random.default_rng(123)
        w = rng.normal(size=(4, 8))
        b = rng.normal(size=4)
        a = rng.normal(size=(4, 8))
        c = rng.normal(size=4)
        x = rng.normal(size=(64, 8))
        y = rng.normal(size=(11, 8))
        u, v, _ = fold(w, b, x, (x @ (a - w).T + c - b)[None])
        np.testing.assert_allclose(y @ u.T + v, y @ a.T + c, atol=1e-12)
        self.assertEqual(u.shape, w.shape)
        self.assertEqual(v.shape, b.shape)

    def test_affine_veto(self):
        a = np.eye(2)
        b = np.array([0.3, 0.7])
        x = np.array([[0.0, 0.0], [1.0, 0.0], [0.0, 1.0]])
        r = np.ones((2, 3, 2))
        r[1, :, 0] = -0.2
        u, v, steps = fold(a, b, x, r)
        np.testing.assert_array_equal(u[0], a[0])
        self.assertEqual(v[0], b[0])
        self.assertAlmostEqual(v[1], b[1] + 1)
        self.assertEqual(steps[0].factor, 0.0)


if __name__ == "__main__":
    unittest.main()
