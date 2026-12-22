import unittest

import numpy as np
from scipy.optimize import linprog

from . import resolution as r


class TestResolution(unittest.TestCase):
    def test_endpoints_and_incompatible_difference(self):
        self.assertTrue(r.permits([0.1, -0.1, -0.2], [0.1, -0.1, -0.2], 1))
        self.assertFalse(r.permits([0.1, -0.1, -0.2], [0.1, -0.1, -0.2], -1))
        self.assertFalse(r.permits([-1, -1, -0.19], [1, 1, 0.19], 1))
        self.assertFalse(r.permits([-1, -1, -0.19], [1, 1, 0.19], -1))
        with self.assertRaises(ValueError):
            r.permits([0, 0, 0], [-1, 1, 1], 1)

    def test_compare_to_linear_program(self):
        rng = np.random.default_rng(3571)
        for _ in range(80):
            lo, hi = np.sort(rng.uniform(-0.6, 0.6, (2, 3)), axis=0)
            for s in (-1, 1):
                a = [[-s, 0], [0, s], [-1, 1], [1, -1]]
                b = [-0.1, -0.1, hi[2], -lo[2]]
                sol = linprog(
                    [0, 0],
                    A_ub=a,
                    b_ub=b,
                    bounds=list(zip(lo[:2], hi[:2], strict=True)),
                )
                self.assertEqual(sol.success, r.permits(lo, hi, s))

    def test_two_different_directions_cannot_qualify(self):
        row = {
            "key": "test",
            "lower": [[0.1, -0.3, -1], [-0.3, 0.1, 0]],
            "upper": [[0.3, -0.1, 0], [-0.1, 0.3, 1]],
            "values": [[0.2, -0.2, -0.4], [-0.2, 0.2, 0.4]],
            "replicated": False,
        }
        a = r.assess([row])
        self.assertEqual(a["allowed"], 0)
        self.assertIsNone(a["best_replicated_margin"])
