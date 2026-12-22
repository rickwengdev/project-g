import unittest

import numpy as np

from . import measure, stats


class TestTriangle(unittest.TestCase):
    def test_candidate_invariance(self):
        a = np.array([[0, 0, 10, 12, 1], [0, 0, 10, 12, 2], [8, 8, 5, 5, 1]], float)
        b = np.array([[2, 0, 10, 10, 1], [0, 0, 10, 10, 2], [0, 0, 10, 10, 2]], float)
        x = measure.candidates(a, b)
        y = measure.candidates(b, a)
        self.assertEqual(x.shape, (4, 1, 5))
        np.testing.assert_array_equal(x[:2], y[1::-1])
        np.testing.assert_array_equal(x[2:], y[2:])
        np.testing.assert_array_equal(x[2, 0], [1, 0, 10, 11, 1])
        np.testing.assert_allclose(x[3, 0, :2] + x[3, 0, 2:4] / 2, [6, 5.5])
        self.assertEqual(measure.measure(a, b, b, True)[0], 1)
        self.assertEqual(measure.measure(a, b, b[:0], True)[0], 1)
        self.assertEqual(measure.measure(a[:0], b, b, True)[0], 0)

    def test_assignment_non_greedy(self):
        v = np.array([[1, 1], [1, 0]], bool)
        self.assertEqual(measure.assignment(v), 2)
        rng = np.random.default_rng(47)
        for _ in range(70):
            x = rng.uniform(1, 20, (10, 5))
            x[:, 4] = rng.integers(1, 4, len(x))
            t = x.copy()
            t[:, :4] += rng.random((10, 4))
            for level in stats.THRESHOLDS:
                self.assertEqual(
                    measure.assignment(measure.overlap(x, t) >= level),
                    measure.independent(x, t, level),
                )

    def test_mask_and_counts(self):
        x = np.array([[0, 0, 8, 10, 2], [0, 0, 8, 10, 1]], float)
        y = np.array([[0, 0, 6, 10, 2]], float)
        n, m, hits, mass = measure.measure(x, x, y, True)
        self.assertEqual((n, m), (2, 1))
        np.testing.assert_array_equal(hits, [[1, 1, 0]] * 4)
        np.testing.assert_allclose(mass, 0.75)

    def test_grouped_gamma(self):
        x = np.array([[5, 1, -1] * 3 + [2], [20, 5, 2] * 3 + [4]])
        plan = {"draws": 2000, "seed": 1509}
        y = stats.draw(x, "C", plan)
        np.testing.assert_allclose(y[0, 0], 200 * np.array([22, 6]) / 90)
        np.testing.assert_array_equal(y[:, 0], y[:, 1])
        self.assertFalse(np.array_equal(y, stats.draw(x, "D", plan)))
        with self.assertRaises(ValueError):
            stats.draw(x[::-1], "C", plan)

    def test_verdict(self):
        plan = {"draws": 2000, "seed": 10, "margin": 0.10}
        for original, want in [
            (1, "uniform_gain"),
            (2, "not_established"),
            (3, "counterexample"),
        ]:
            p = {
                "candidates": 5,
                "reference": 5,
                "hits": [[original] * 3, [1] * 3, [2] * 3, [2] * 3],
                "iou_sum": [2] * 4,
            }
            h = {
                "totals": dict.fromkeys(stats.SOURCES, p),
                "groups": [[10, 2 - original, 1] * 3 + [1]],
                "images": 1,
            }
            verdict = stats.results(dict.fromkeys(stats.SPLITS, h), plan)["decision"]
            self.assertEqual(verdict, want)
