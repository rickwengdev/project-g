import unittest

import numpy as np

from . import policy


class TestPolicy(unittest.TestCase):
    def test_rematch_recovers(self):
        rng = np.random.default_rng(31)
        data = []
        truth = []
        a = np.array([0.01, -0.05, 0.2, 0.15])
        for _ in range(16):
            p = np.array(
                [
                    [40.0, 75.0, *rng.uniform(20, 40, 2), 0.94],
                    [190.0, 75.0, 38.0, 35.0, 0.8],
                ]
            )
            data.append(p)
            truth.append((policy.shift(p, a)[:, :4], np.ones(2, bool)))
        block = policy.fit_donor(data, truth, 16)
        np.testing.assert_allclose(block["anchor"], a, atol=1.0e-12)
        _, slopes, proof = policy.directions([block] * 4, block["anchor"])
        np.testing.assert_allclose(slopes["joint"], 0.0, atol=1.0e-10)
        self.assertLessEqual(proof["fit_lower"], proof["fit_upper"] + 1.0e-12)

    def test_no_reference(self):
        gt = [(np.empty((0, 4)), np.array([], bool))] * 4
        self.assertIsNone(policy.fit_donor([np.empty((0, 5))] * 4, gt, 4))

    def test_no_label_in_move(self):
        x = np.array([[2, 3, 9, 5, 0.8]], "f")
        d = {
            "anchor": [0.0] * 4,
            "slope": np.zeros((3, 4)).tolist(),
            "center": [0.0] * 3,
        }
        np.testing.assert_array_equal(x, policy.move(x, d))
        self.assertEqual(policy.move(x[:0], d).shape, (0, 5))
