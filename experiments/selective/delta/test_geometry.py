import unittest

import numpy as np

from . import geometry


class Geometry(unittest.TestCase):
    def test_center_and_dimensions(self):
        b = np.array([[12.0, 17.0, 30.0, 10.0, 0.2], [9.0, 6.0, 12.0, 20.0, 0.5]])
        d = [-0.4, 0.8, np.log(1.3), np.log(0.8)]
        y = geometry.apply(b, d)
        np.testing.assert_allclose(
            y[:, :2] + y[:, 2:4] * 0.5,
            b[:, :2] + b[:, 2:4] * 0.5 + np.array([-0.4, 0.8]),
        )
        np.testing.assert_allclose(y[:, 2:4], b[:, 2:4] * [1.3, 0.8])
        np.testing.assert_array_equal(y[:, 4], b[:, 4])
        np.testing.assert_array_equal(geometry.apply(b, np.zeros(4)), b)
        self.assertEqual(geometry.apply(b[:0], d).shape, (0, 5))

    def test_fold(self):
        rng = np.random.default_rng(37)
        w = rng.standard_normal((4, 9))
        b = np.array([15.0, 18.0, 35.0, 45.0])
        x = rng.standard_normal((123, 9))
        d = np.array([-0.5, 1.0, -0.03, 0.06])
        u, v = geometry.fold_xywh(w, b, d)
        np.testing.assert_allclose(
            x @ u.T + v, geometry.apply(x @ w.T + b, d), atol=1.0e-11, rtol=0
        )
        self.assertEqual(u.shape, w.shape)

    def test_invalid(self):
        with self.assertRaises(ValueError):
            geometry.transform([0, 0, np.nan, 1])
        with self.assertRaises(ValueError):
            geometry.fold_xywh(np.eye(3), np.zeros(3), np.zeros(4))
        with self.assertRaises(ValueError):
            geometry.apply(np.ones((3, 4), int), np.zeros(4))
