"""Verify the exact observable and non-observable components."""

import unittest

import numpy as np

from . import observe, solve


def simulate():
    rng = np.random.default_rng(14083)
    t = np.array([observe.schedule("field", i)[0] for i in range(160)])
    mag = np.column_stack([t * 0 + 1, 1 - t, 1 + t])[:, :, None]
    width = rng.uniform(6, 130, (len(t), 1, 2))
    truth = rng.uniform(95, 520, (len(t), 1, 2))
    offset = rng.uniform(-2, 2, (len(t), 1, 2))
    p = 320 + (truth - 320) * mag - offset
    boxes = np.concatenate((p - width * mag / 2, width * mag, np.ones_like(p)), 2)
    return boxes, t, offset[:, 0], mag


class Scale(unittest.TestCase):
    def test_inverse(self):
        b, t, u, _ = simulate()
        np.testing.assert_allclose(solve.identify(b, t, 320.0), u, atol=1e-12)

    def test_injection(self):
        b, t, u, _ = simulate()
        b[:, :, :2] += [2.0, -1.3]
        np.testing.assert_allclose(
            solve.identify(b, t, 320.0), u - [2.0, -1.3], atol=1.0e-12
        )

    def test_proportional_bias_unobservable(self):
        b, t, u, a = simulate()
        b[:, :, :2] += a * [10, -3]
        np.testing.assert_allclose(solve.identify(b, t, 320.0), u, atol=1e-12)

    def test_origin(self):
        b, t, u, _ = simulate()
        np.testing.assert_allclose(solve.identify(b, t, 319.5), u - 0.5, atol=1.0e-12)

    def test_invalid(self):
        b, t, *_ = simulate()
        with self.assertRaises(ValueError):
            solve.identify(b, t * 0, 320.0)
        b[1, 0, 3] = 0
        with self.assertRaises(ValueError):
            solve.identify(b, t, 320.0)


if __name__ == "__main__":
    unittest.main()
