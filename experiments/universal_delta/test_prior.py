import unittest

import numpy as np

from . import prior


class TestPrior(unittest.TestCase):
    def test_affine(self):
        r = np.random.default_rng(844)
        a = r.normal(size=(33, 7))
        b = r.normal(size=33)
        y = prior.moment(a, b, np.linalg.norm(a, axis=1), "identity")
        np.testing.assert_allclose(
            y, a @ a.T + np.outer(b, b), rtol=1.0e-10, atol=1.0e-12
        )

    def test_eval(self):
        rng = np.random.default_rng(621)
        a = rng.normal(size=(7, 5))
        b = rng.normal(size=7)
        s = np.linspace(-1.1, 1.7, 7)
        z = rng.normal(size=(100000, 5)) @ a.T / np.linalg.norm(a, axis=1)
        for name in ("relu", "hardswish", "gelu", "silu"):
            L = prior.moment(a, b, s, name)
            u = prior.activation(b + s * z, name)
            np.testing.assert_allclose(L, u.T @ u / len(u), rtol=0.035, atol=0.014)
            self.assertGreaterEqual(np.linalg.eigvalsh(L)[0], -1.0e-10)

    def test_eliminate(self):
        q = np.diag([5.0, 1.0, 4.0, 2.0, 3.0])
        w = np.ones((5, 2))
        np.testing.assert_array_equal(prior.eliminate(q, w, 3, block=1), [0, 2, 4])
        self.assertRaises(ValueError, prior.projection, q, w, [0, 2, 2])
        np.testing.assert_allclose(prior.projection(q, w, [1, 3]), w[[1, 3]])
        y = np.ones((20, 2))
        M = y.T @ y
        np.testing.assert_allclose(
            prior.projection(M, np.ones((2, 3)), [1], ridge=0.0), np.full((1, 3), 2.0)
        )
