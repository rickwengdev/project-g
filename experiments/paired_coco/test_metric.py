import unittest

import numpy as np

from . import metric, policies
from .protocol import COCO_IDS


class TestMetric(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        # Fresh checkouts have no local data directory for the C++ test build.
        metric.DATA.mkdir(parents=True, exist_ok=True)

    def test_crowd_priority_and_duplicate(self):
        q = np.array([[0, 0, 20, 20, 1, 1], [0, 0, 12, 10, 1, 0]], "d")
        p = np.array(
            [
                [0, 0, 10, 10, 0.9, 1],
                [0, 0, 10, 10, 0.8, 1],
                [1, 1, 8, 8, 0.7, 1],
                [0, 0, 10, 10, 0.6, 2],
            ],
            "d",
        )
        np.testing.assert_array_equal(
            metric.state(metric.stack([p]), metric.stack([q]), 0.75), [1, -1, -1, 0]
        )
        np.testing.assert_array_equal(
            metric.state(metric.stack([p]), metric.stack([q[1:]]), 0.75), [1, 0, 0, 0]
        )

    def test_tied_iou(self):
        g = np.array([[0, 0, 8, 8, 1, 0], [2, 0, 8, 8, 1, 0]], "d")
        p = np.array([[1, 0, 8, 8, 0.7, 1], [2, 0, 8, 8, 0.7, 1]], "d")
        np.testing.assert_array_equal(
            metric.state(metric.stack([p]), metric.stack([g]), 0.75), [1, 0]
        )

    def test_official(self):
        rng = np.random.default_rng(731)
        cats = COCO_IDS[:6]
        empty = np.empty((0, 6), "d")
        for _ in range(10):
            pred = []
            gt = []
            for _j in range(24):
                q = rng.uniform(2, 15, (9, 6))
                q[:, 4] = rng.choice(cats, len(q))
                q[:, 5] = rng.binomial(1, 0.2, len(q))
                g = np.vstack((q, q[:1]))
                p = np.vstack((g[:, :4], g[:3, :4]))
                p = np.maximum(0.25, p + rng.normal(size=p.shape))
                s = np.sort(rng.choice([0.3, 0.4, 0.6, 0.8, 0.9], len(p)))[::-1]
                pred.append(np.column_stack((p, s, np.r_[g[:, 4], g[:3, 4]])))
                gt.append(g)
            gt[0] = empty
            pred[1] = empty
            a = metric.Response(pred, cats)
            samples = rng.exponential(size=(4, len(gt)))
            samples[0] = 1.0
            custom = a.run(metric.stack(gt), samples, cats)
            np.testing.assert_allclose(
                custom[:, 0], metric.official(pred, gt, cats), rtol=0, atol=1.0e-10
            )
            np.testing.assert_allclose(
                custom,
                a.run(metric.stack(gt), samples * 1.75, cats),
                rtol=0,
                atol=1.0e-10,
            )

    def test_weights(self):
        rng = np.random.default_rng(73)
        for n in range(1, 120, 5):
            flags = rng.choice([-1, 0, 1], n).astype("b")
            ix = rng.integers(0, 9, n, dtype="i")
            target = np.r_[ix[flags == 1], np.array([0, 2], "i")]
            w = rng.exponential(size=(3, 9))
            found = metric.category(9, ix, flags, target, w)
            expected = []
            for draw in w:
                tp = (draw[ix] * (flags == 1)).cumsum()
                pos = (draw[ix] * (flags >= 0)).cumsum()
                p = tp / pos.clip(1.0e-30)
                r = tp / draw[target].sum()
                expected.append(
                    100 * np.mean([p[r >= t].max(initial=0.0) for t in metric.GRID])
                )
            np.testing.assert_allclose(found, expected, rtol=0, atol=1.0e-10)

    def test_geometry(self):
        p = np.array(
            [[1, 1, 8, 8, 1, 0], [20, 0, 10, 10, 2, 0], [30, 0, 5, 5, 1, 1]], "d"
        )
        q = np.array(
            [
                [2, 1, 8, 8, 1, 0],
                [20, 0, 10, 10, 2, 0],
                [20, 0, 10, 10, 2, 0],
                [30, 0, 5, 5, 1, 0],
            ],
            "d",
        )
        out, matched, _ = policies.replace(p, q)
        self.assertEqual(len(matched), 1)
        np.testing.assert_array_equal(out[1:], p[1:])
        np.testing.assert_array_equal(out[0], q[0])

    def test_estimate(self):
        p = np.array([[1, 1, 8, 8, 0.75, 1], [20, 0, 10, 10, 0.77, 2]], "d")
        q = policies.action([p], [0.01, -0.01, 0.10, -0.06])[0]
        q[:, 4] = q[:, 5]
        q[:, 5] = 0
        estimate = policies.learn([p] * 50, [q] * 50)
        np.testing.assert_allclose(
            estimate["delta"], [0.01, -0.01, 0.04, -0.04], atol=1.0e-10
        )
        self.assertRaises(ValueError, policies.learn, [p], [q])
