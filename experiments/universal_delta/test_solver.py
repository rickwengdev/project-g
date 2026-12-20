import unittest

import numpy as np
from scipy.optimize import minimize

from .solver import gains, moments, reference, solve


class TestDual(unittest.TestCase):
    def test_scalar(self):
        a = solve([[1]], [[1], [3]])
        np.testing.assert_allclose(a.delta, [1.0])
        self.assertAlmostEqual(a.lower, 0.5)
        self.assertLess(a.gap, 1e-10)
        self.assertEqual(a.status, "accepted")

    def test_conflict_and_insufficient_support(self):
        for g in [[[-1], [1]], [[0], [2]], [[0], [0]]]:
            a = solve([[1]], g)
            np.testing.assert_array_equal(a.delta, [0.0])
            self.assertAlmostEqual(a.lower, 0)
        a = solve([[1]], [[1]], minimum_gain=0.6)
        np.testing.assert_array_equal(a.delta, [0.0])
        self.assertEqual(a.status, "no_supported_gain")

    def test_directions_not_a_ball(self):
        g = np.array([[1.0, 3.0], [1.0, -3.0]])
        np.testing.assert_allclose(reference(np.eye(2), g, "ball"), [0.0, 0.0])
        a = solve(np.eye(2), g)
        np.testing.assert_allclose(a.delta, [1.0, 0.0], atol=1e-10)
        self.assertAlmostEqual(a.lower, 0.5)

    def test_distinct_hessian_scalar(self):
        h = np.asarray([[[1.0]], [[7.0]]])
        a = solve(h, [[1.0], [3.0]])
        np.testing.assert_allclose(a.delta, [2 / 3], atol=1e-7)
        self.assertAlmostEqual(a.lower, 4.0 / 9, places=6)

    def test_reparameterization(self):
        rng = np.random.default_rng(675)
        a = rng.normal(size=(5, 7, 7))
        h = a.transpose(0, 2, 1) @ a + np.eye(7)
        g = rng.normal(size=(5, 7, 3))
        p = rng.normal(size=(7, 7)) + 4.0 * np.eye(7)
        r = solve(h, g)
        q = solve(p.T @ h @ p, p.T @ g)
        self.assertEqual(r.status, "accepted")
        np.testing.assert_allclose(r.delta, p @ q.delta, atol=3e-7)
        self.assertAlmostEqual(r.lower, q.lower, places=6)

    def test_independent_primal(self):
        rng = np.random.default_rng(1948)
        for shared in (True, False):
            for k in range(16):
                x = rng.normal(size=(4, 8, 2))
                a = x.transpose(0, 2, 1) @ x + 0.01 * np.eye(2)
                h = a[0] if shared else a
                g = rng.normal(size=(4, 2, 2))
                g[:, 0, 0] += 2
                solved = solve(h, g)

                def constraints(z, g=g, h=h):
                    return gains(h, g, z[:4].reshape(2, 2)) - z[-1]

                ref = minimize(
                    lambda z: -z[-1],
                    np.zeros(5),
                    method="SLSQP",
                    constraints={"type": "ineq", "fun": constraints},
                    options={"maxiter": 400, "ftol": 1e-12},
                )
                self.assertTrue(ref.success or np.all(constraints(ref.x) > -1e-7))
                self.assertAlmostEqual(-ref.fun, solved.lower, places=6)
                self.assertLessEqual(solved.lower, solved.upper + 1e-10)
                self.assertAlmostEqual(solved.weights.sum(), 1.0, places=10)
                self.assertTrue((solved.weights >= 0).all())

    def test_zero_rank_rejection(self):
        for bad in [
            np.zeros((2, 2)),
            np.diag([1.0, -1.0]),
            [[1.0, 2.0], [3.0, 4.0]],
            [[1, 0], [0, np.nan]],
        ]:
            with self.assertRaises(ValueError):
                solve(bad, [[1.0, 2.0]])

    def test_finite_replay(self):
        rng = np.random.default_rng(22)
        x = rng.normal(size=(4, 60, 7))
        y = rng.normal(size=(4, 60, 2))
        h, g = moments(x, y, damping=0.0, relative=True)
        a = solve(h, g)
        for idx, (u, v) in enumerate(zip(x, y, strict=True)):
            relative = float(1 - np.sum((v - u @ a.delta) ** 2) / np.sum(v * v))
            self.assertAlmostEqual(relative, 2 * a.gains[idx], places=10)


if __name__ == "__main__":
    unittest.main()
