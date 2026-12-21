import unittest

import numpy as np

from . import semantic


class TestDirections(unittest.TestCase):
    def test_invariant(self):
        rng = np.random.default_rng(955)
        x = rng.normal(size=(12, 4))
        cov = x.T @ x
        mu = rng.normal(size=4)
        J = rng.normal(size=(4, 10))
        result = semantic.class_moment(mu, cov, J)
        self.assertAlmostEqual(result.trace(), cov.trace() + mu @ mu)
        np.testing.assert_allclose(
            semantic.class_moment(mu, cov, J[:, ::-1] * np.arange(1, 11)), result
        )
        a = rng.normal(size=(4, 4))
        rot, _ = np.linalg.qr(a)
        np.testing.assert_allclose(
            semantic.class_moment(rot @ mu, rot @ cov @ rot.T, rot @ J),
            rot @ result @ rot.T,
        )
        self.assertGreater(np.linalg.eigvalsh(result).min(), 0.0)

    def test_degenerate(self):
        mu = np.zeros(4)
        np.testing.assert_array_equal(
            semantic.class_moment(mu, np.eye(4), np.zeros((4, 6))), np.eye(4)
        )
        self.assertRaises(ValueError, semantic.class_moment, mu, -np.eye(4), np.eye(4))
