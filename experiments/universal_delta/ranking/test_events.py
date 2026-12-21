import unittest
from fractions import Fraction as Q

import numpy as np

from experiments.selective.public import pg_metrics as pg

from . import curve, events


def exact(p, g, axis, t):
    a = [Q(float(v)) for v in p]
    b = [Q(float(v)) for v in g]
    b[axis] += t
    area = (a[2] + 1) * (a[3] + 1) + (b[2] + 1) * (b[3] + 1)
    mid = 1
    for j in (0, 1):
        mid *= max(0, min(a[j] + a[j + 2] + 1, b[j] + b[j + 2] + 1) - max(a[j], b[j]))
    return mid / (area - mid) if mid > 0 else 0


def brute(rows, targets, axis, t, threshold):
    indices = pg.bins(np.concatenate([p[:, 4] for p in rows]))
    all_bins = np.zeros((1000, 6))
    count = sum(mask.sum(0) for _, mask in targets)
    i = 0
    for preds, (boxes, mask) in zip(rows, targets, strict=True):
        used = set()
        for p in preds:
            slot = indices[i]
            i += 1
            if not len(boxes):
                continue
            values = [exact(p, b, axis, t) for b in boxes]
            j = values.index(max(values))
            if values[j] < Q(threshold, 100):
                all_bins[slot, :3] += 1
            else:
                all_bins[slot, :3] += mask[j]
                if j not in used:
                    all_bins[slot, 3:] += mask[j]
                    used.add(j)
    return 100 * pg.integrate(all_bins, count)


class TestEvents(unittest.TestCase):
    def test_random(self):
        rng = np.random.default_rng(24)
        for trial in range(6):
            rows = []
            gt = []
            for n in (3, 5, 2):
                boxes = rng.integers(0, 5, (n, 4)).astype("d")
                boxes[:, 2:] += 6
                p = np.column_stack(
                    [
                        boxes + np.round(rng.normal(size=boxes.shape), 1),
                        np.arange(n, 0, -1),
                    ]
                )
                p[:, 4] /= n
                rows.append(p)
                valid = rng.random((n, 3)) > 0.4
                valid[0] = True
                gt.append((boxes, valid))
            for axis in (0, 1):
                iou = 50 if trial % 2 else 75
                f, _ = events.sweep(rows, gt, axis=axis, iou=iou)
                tests = {f.where(j) for j in range(len(f.y))} | {
                    Q(i, 8) for i in range(-16, 17)
                }
                for t in tests:
                    np.testing.assert_allclose(
                        f.at(t), brute(rows, gt, axis, t, iou), atol=1.0e-9
                    )

    def test_tie(self):
        # Two symmetric matches. At the switch the first is ignored for Hard.
        # Two score-tied detections select the first row for a duplicate.
        targets = [
            (
                np.array([[2.0, 0, 12, 12], [0.0, 0, 12, 12]]),
                np.array([[1, 1, 0], [1, 1, 1]], bool),
            )
        ]
        p = [
            np.array(
                [[1.0, 0, 12, 12, 0.95], [2.0, 0, 12, 12, 0.95], [0.0, 0, 12, 12, 0.25]]
            )
        ]
        f, info = events.sweep(p, targets)
        self.assertGreater(info["multiple"], 0)
        for j in range(len(f.y)):
            t = f.where(j)
            np.testing.assert_allclose(
                f.y[j], brute(p, targets, 0, t, 75), atol=1.0e-11
            )

    def test_vertex(self):
        # A 3x4 and a 4x3 rectangle have max IoU .6, while 3x4 vs 3x3
        # attains .75 only when their equal-width intervals coincide.
        p = [np.array([[0.0, 0.0, 2.0, 3.0, 0.2]])]
        gt = [(np.array([[0.5, 0.0, 2.0, 2.0]]), np.ones((1, 3), bool))]
        f, _ = events.sweep(p, gt, iou=75)
        self.assertEqual(f.at(Q(-1, 2))[0], 100)
        self.assertEqual(int((f.y[:, 0] > 0).sum()), 1)
        for i in range(len(f.y)):
            np.testing.assert_equal(brute(p, gt, 0, f.where(i), 75), f.y[i])

    def test_overlay(self):
        f = curve.Curve(tuple(map(Q, [-2, -1, 1, 2])), np.array([0, 1, 2, 3, 4, 5, 6]))
        alt = f.reflected(Q(0))
        for t in np.arange(-2.0, 2.125, 0.125):
            self.assertEqual(alt.at(Q(t)), f.at(Q(-t)))
        b = curve.difference(f, f.shifted(Q(1, 2)), Q(1))
        for j, t in enumerate(b.y):
            q = b.where(j)
            self.assertEqual(t, f.at(q) - f.at(q - Q(1, 2)))
        self.assertRaises(ValueError, f.on, (-2, 2))
        self.assertRaises(ValueError, f.at, 3)
        c = curve.Curve(tuple(map(Q, [-1, 0, 1])), np.array([1, 1, 1, -1, 1]))
        self.assertEqual(curve.stable(c)["radius"], 0.0)
