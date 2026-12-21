import unittest

import numpy as np
from scipy.optimize import minimize

from . import ambiguity, solver


class TestAmbiguity(unittest.TestCase):
    def test_known_radius(self):
        M = np.diag([4.0, 1.0])
        G = np.array([[4.0, 1.0], [4.0, -2.0]])
        r = ambiguity.critical(M, G)
        self.assertAlmostEqual(r.upper, 2.0)
        self.assertAlmostEqual(r.lower, 2.0)
        np.testing.assert_allclose(r.direction, [0.5, 0.0], atol=1.0e-8)
        a = ambiguity.solve(M, G, M, 0.5)
        np.testing.assert_allclose(a.delta, [0.75, 0.0], atol=1.0e-8)
        self.assertAlmostEqual(a.lower, 1.125)
        b = ambiguity.solve(7 * M, G, M, 2.0)
        self.assertEqual(b.status, "common_error_can_cancel")
        np.testing.assert_allclose(b.weights @ G + b.error, [0.0, 0.0], atol=1.0e-10)

    def test_matrix(self):
        rng = np.random.default_rng(431)
        for _ in range(20):
            A = rng.normal(size=(12, 3))
            H = A.T @ A + 0.1 * np.eye(3)
            G = rng.normal(size=(5, 3, 4))
            ref = solver.solve(H, G)
            s = ambiguity.critical(H, G)
            q = ambiguity.solve(H, G, H, s.upper * 0.7)
            self.assertEqual(q.status, "accepted")
            np.testing.assert_allclose(
                q.delta, 0.3 * ref.delta, rtol=1.0e-5, atol=1.0e-7
            )
            self.assertAlmostEqual(ref.lower * (0.3**2), q.lower, places=6)

    def test_distinct_curvatures(self):
        rng = np.random.default_rng(23)
        for trial in range(40):
            X = rng.normal(size=(3, 7, 5))
            h = X.transpose(0, 2, 1) @ X + np.eye(5)[None] * 0.01
            g = rng.normal(size=(3, 5))
            M = np.diag(np.exp(rng.normal(size=5)))
            r = ambiguity.critical(M, g)
            rho = r.upper * rng.uniform(0.01, 0.97)
            out = ambiguity.solve(h, g, M, rho)
            self.assertEqual(out.status, "accepted")
            self.assertLessEqual(
                np.linalg.norm(np.linalg.solve(np.linalg.cholesky(M), out.error)),
                rho + 1.0e-9,
            )

            def check(x, h=h, g=g, M=M, rho=rho):
                return (
                    solver.gains(h, g, x[:-1])
                    - rho * np.sqrt(x[:-1] @ M @ x[:-1])
                    - x[-1]
                )

            ref = minimize(
                lambda x: -x[-1],
                np.r_[out.delta * 0.7, 0.0],
                method="SLSQP",
                constraints={"type": "ineq", "fun": check},
                options={"ftol": 1.0e-11, "maxiter": 300},
            )
            self.assertGreaterEqual(out.upper + 3.0e-7, ref.x[-1])
            self.assertLessEqual(out.lower - 3.0e-7, ref.x[-1])
            self.assertAlmostEqual(
                out.lower,
                float(min(solver.gains(h, g + out.error, out.delta))),
                places=7,
            )
            nominal = ambiguity.solve(h, g, M, 0.0)
            self.assertAlmostEqual(nominal.lower, solver.solve(h, g).lower, places=5)

    def test_absolute_response(self):
        x = np.eye(4)
        z = 0.3 * x
        d, adversary = ambiguity.response_radius(x, np.zeros_like(x), z)
        self.assertAlmostEqual(d, 1.7)
        self.assertAlmostEqual(np.linalg.norm(adversary), d)
        self.assertAlmostEqual(
            np.linalg.norm(x + adversary - z), np.linalg.norm(x + adversary)
        )
        self.assertGreater(
            np.linalg.norm(x + adversary * 1.01 - z),
            np.linalg.norm(x + adversary * 1.01),
        )
        self.assertLess(ambiguity.response_radius(x, x, z)[0], 0.0)
        self.assertEqual(ambiguity.response_radius(x, x, x)[0], 0.0)
        self.assertRaises(ValueError, ambiguity.response_radius, x, x, [1, 2])
        self.assertRaises(
            ValueError, ambiguity.solve, np.eye(2), np.eye(2), np.eye(2), -0.1
        )
