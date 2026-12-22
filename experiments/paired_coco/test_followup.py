import unittest

import numpy as np

from . import followup as f


class TestFollowup(unittest.TestCase):
    def test_reverse_preserves_rest(self):
        u = np.array(
            [[1, 1, 10, 10, 1, 0], [1, 1, 10, 10, 2, 0], [1, 1, 10, 10, 3, 0]], float
        )
        v = np.array(
            [
                [0, 1, 10, 11, 1, 0],
                [1, 1, 10, 10, 2, 0],
                [1, 1, 10, 10, 2, 0],
                [1, 1, 10, 10, 3, 1],
            ],
            float,
        )
        i, j, y = f.swap(u, v)
        np.testing.assert_array_equal(i, [0])
        np.testing.assert_array_equal(j, [0])
        np.testing.assert_array_equal(y[0], u[0])
        np.testing.assert_array_equal(y[1:], v[1:])
        np.testing.assert_array_equal(f.swap(u[:0], v)[2], v)
        self.assertEqual(len(f.swap(u, v[:0])[2]), 0)

    def test_reapply_shift(self):
        rng = np.random.default_rng(41)
        u = rng.uniform(1, 10, (300, 6))
        v = rng.uniform(1, 10, (300, 6))
        a = f.move(u, f.shifts(u, v))
        np.testing.assert_allclose(a[:, :4], v[:, :4], rtol=1e-12)
        np.testing.assert_array_equal(a[:, 4:], u[:, 4:])
        with self.assertRaises(ValueError):
            f.move(u, np.zeros((1, 4)))

    def test_factorial_identity(self):
        m = lambda x: np.array([x], float)
        x = f.two_orders(m(12), m(15), m(8), m(10))
        np.testing.assert_allclose(x[:, 0], [3, 2, -4, -5, 2.5, -4.5, -1, -2])
        flipped = f.two_orders(m(10), m(8), m(15), m(12))
        np.testing.assert_allclose(x[[4, 5, 7]], -flipped[[4, 5, 7]])
        np.testing.assert_allclose(x[6], flipped[6])

    def test_displacement_strata(self):
        rows = np.array(
            [[0, 0, n, n, c, 0] for c in [1, 3] for n in [24, 25, 32, 33, 95, 96, 97]],
            float,
        )
        groups = f.groups(rows)
        self.assertEqual(list(map(len, groups)), [2, 3, 2, 2, 3, 2])
        mix = f.permute(np.random.default_rng(417), groups, len(rows))
        for g in groups:
            self.assertEqual(sorted(mix[g]), list(g))

    def test_convention_threshold(self):
        cols = np.zeros((3, 6))
        cols[:, 4] = [1, 1, 2]
        x = (
            (None, cols, None),
            np.arange(3),
            np.array([[0] * 4, [2] * 4, [10] * 4]),
            None,
        )
        med, table, m = f.convention(x, 2)
        self.assertEqual(m["fallback"], 79)
        np.testing.assert_allclose(table[1], 1)
        np.testing.assert_allclose(table[2], med)
        np.testing.assert_allclose(table[3], med)
