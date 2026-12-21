import unittest

import numpy as np

from . import attribution as a


class TestContributions(unittest.TestCase):
    def test_interaction(self):
        v = (
            a.FLAGS @ np.array([1.0, 2.0, 3.0, 4.0])
            + 5.0
            + 6.0 * a.FLAGS[:, 1] * a.FLAGS[:, 3]
        )
        rows = np.tile(v[None, :, None], (8, 1, 2))
        observed = a.shapley(rows)
        for n, x in zip(a.NAMES, [1.0, 5.0, 3.0, 7.0], strict=True):
            np.testing.assert_allclose(observed[n], x, atol=1.0e-11)
