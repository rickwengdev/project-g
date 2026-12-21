import itertools
import unittest
from fractions import Fraction as Q

import numpy as np

from . import optimize
from .curve import Curve


def direct(f, d, r):
    p = sorted({-r, r} | {x + s for s in (d, 0) for x in f.x if -r <= x + s <= r})
    z = [*p, *[(a + b) / 2 for a, b in itertools.pairwise(p)]]
    return min(f.at(t - d) - f.at(t) for t in z)


def exhaustive(f, r, u):
    fixed = {-r, r} | {t for t in f.x if -r <= t <= r}
    steps = sorted({-u, u} | {g - v for g in fixed for v in f.x if -u <= g - v <= u})
    candidates = [*steps, *[(a + b) / 2 for a, b in itertools.pairwise(steps)]]
    return max(direct(f, t, r) for t in candidates)


class TestOptimize(unittest.TestCase):
    def test_all_intersections(self):
        rng = np.random.default_rng(485)
        r = Q(1, 2)
        u = Q(3, 2)
        for _ in range(50):
            knots = tuple(
                sorted({Q(-2), Q(2)} | {Q(int(x), 9) for x in rng.integers(-17, 18, 6)})
            )
            f = Curve(knots, rng.integers(-9, 8, 2 * len(knots) - 1))
            optimum = exhaustive(f, r, u)
            p = optimize.maximize(f, limit=12)
            self.assertGreaterEqual(p["upper"], optimum)
            self.assertLessEqual(p["lower"], optimum)
            self.assertEqual(direct(f, Q(p["continuous"]), r), p["lower"])
            self.assertEqual(direct(f, Q(p["deploy"]), r), p["deploy_min"])
            self.assertGreaterEqual(p["deploy_min"], 0.0)
            if p["tight"]:
                self.assertEqual(p["lower"], optimum)

    def test_conflicting_rules(self):
        f = Curve(tuple(map(Q, [-2, 0, 1, 2])), np.array([0, 0, 1, 9, 9, 9, 9]))
        p = optimize.maximize(f)
        self.assertEqual(p["deploy_min"], 0)
        self.assertTrue(p["tight"])
        self.assertGreater(float(f.at(-Q(p["nominal"]))), float(f.at(0)))
        q = optimize.maximize(f, uncertainty=0)
        self.assertEqual(q["lower"], 8.0)
        self.assertEqual(q["upper"], 8.0)
