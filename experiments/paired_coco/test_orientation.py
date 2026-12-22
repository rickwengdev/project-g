import unittest

import numpy as np

from . import orientation as o


class TestOrientation(unittest.TestCase):
    def test_edge_symmetry_and_frame(self):
        u = np.array(
            [[10, 5, 10, 12, 1, 0], [0, 1, 5, 10, 2, 0], [10, 5, 10, 12, 3, 1]], float
        )
        v = np.array(
            [[8, 5, 11, 12, 1, 0], [1, 1, 5, 10, 2, 0], [9, 6, 12, 11, 3, 0]], float
        )
        i, a, b, n = o.matched(u, v, (50, 50))
        self.assertEqual(n, 2)
        self.assertEqual(i.tolist(), [0])
        np.testing.assert_array_equal(o.edge_shift(u[i], a), -o.edge_shift(u[i], b))
        self.assertAlmostEqual(o.agreement(u[i], a, b)["mean_cosine"], -1)

    def test_triangle_must_close(self):
        u = np.array([[10, 1, 10, 10, 1, 0], [5, 2, 10, 10, 2, 0]], float)
        v = u.copy()
        w = u.copy()
        v[:, 0] += [3, 1]
        w[:, 0] -= [3, 1]
        i, a, b, n = o.triple(u, v[::-1], w, (30, 15))
        self.assertEqual(n, 1)
        self.assertEqual(i.tolist(), [1])
        np.testing.assert_array_equal((a + b) * 0.5, u[i, :4])
        self.assertEqual(o.triple(u, v, w[:0], (50, 50))[3], 0)
