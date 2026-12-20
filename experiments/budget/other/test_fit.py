"""Synthetic checks for deployment without dataset or model downloads."""

import unittest

import numpy as np
from scipy.special import softmax

from .capture import members
from .fit import BINS, TILT, decode, level, regress


class CheckCalibration(unittest.TestCase):
    def test_split_restriction(self):
        for split in ("val", "reserve", "test"):
            with self.assertRaises(ValueError):
                members("wider", split, 8)

    def test_jacobian(self):
        z = np.random.default_rng(2).normal(size=(15, 16))
        p = softmax(z, axis=1)
        jac = p * (BINS - (p @ BINS)[:, None])
        eps = 1e-6
        numerical = (
            (softmax(z + eps * TILT, axis=1) - softmax(z - eps * TILT, axis=1)) @ BINS / (2 * eps)
        )
        np.testing.assert_allclose(jac @ TILT, numerical, rtol=2e-8)
        np.testing.assert_allclose(jac.sum(1), 0, atol=1e-13)

    def test_direction(self):
        data = np.zeros((1, 73), "f")
        data[0, :9] = [1, 0, 0, 0, 320, 320, 120, 120, 0.95]
        op = np.zeros((3, 64, 65))
        op[0, :16, -1] = 0.03 * TILT
        stock = decode(data)
        np.testing.assert_array_equal(stock, decode(data, op * 0))
        out = decode(data, op)
        self.assertLess(out[0, 0], stock[0, 0])
        self.assertAlmostEqual(float(out[0, 0] + out[0, 2]), float(stock[0, 0] + stock[0, 2]), places=4)
        np.testing.assert_array_equal(stock[:, [1, 3, 14]], out[:, [1, 3, 14]])

    def test_head_shapes(self):
        data = np.zeros((6, 73), "f")
        data[:, 3] = [0, 6399, 6400, 7999, 8000, 8399]
        np.testing.assert_array_equal(level(data), [0, 0, 1, 1, 2, 2])
        rng = np.random.default_rng(388)
        samples = rng.normal(size=(60, 74))
        samples[:, 0] = np.arange(60) % 3
        samples[:, 65:69] = 0
        samples[:, 69:] = 1
        for kind in ("slope", "bins", "conditional"):
            op = regress(samples, kind)
            self.assertEqual(op.shape, (3, 64, 65))
            np.testing.assert_array_equal(op, 0)


if __name__ == "__main__":
    unittest.main()
