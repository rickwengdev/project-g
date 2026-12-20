"""Constructive limits of annotation-free bounding-box transport."""

import unittest

import numpy as np

from .ambiguity import iou, witness


class AnnotationShift(unittest.TestCase):
    def test_horizontal_shift_inclusive(self):
        # 30 x 30 effective extent means 29 x 29 in the inclusive xywh protocol.
        b = np.array([0, 0, 30, 30.0])
        offset = np.array([10.0, 0, 10, 0])
        for sign in [-1, 1]:
            gt = b + sign * offset
            self.assertAlmostEqual(float(iou(b, gt)), 0.5)
            self.assertLess(iou(b - sign * offset * 0.01, gt), 0.5)
            self.assertGreater(iou(b + sign * offset * 0.01, gt), 0.5)

    def test_witness(self):
        rng = np.random.default_rng(1611)
        for threshold in [0.5, 0.75]:
            for _ in range(512):
                origin = rng.uniform(20, 100, 2)
                extent = rng.uniform(8, 200, 2)
                a = np.r_[origin, origin + extent]
                for scale in [0.97, 1.0, 1.05]:
                    b = np.r_[origin, origin + extent * scale] + np.tile(
                        rng.normal(0, 2, 2), 2
                    )
                    y = witness(a, b, threshold)
                    self.assertAlmostEqual(iou(a, y), threshold, places=11)
                    self.assertLess(iou(b, y), threshold)
                    self.assertTrue((y[2:] - y[:2] >= 1).all())

    def test_triangle_bound(self):
        rng = np.random.default_rng(813411)

        def boxes():
            origin = rng.normal(0, 1, (10000, 2))
            return np.column_stack([origin, origin + rng.uniform(0.1, 4, (10000, 2))])

        a, b, c = boxes(), boxes(), boxes()
        margin = 1 - iou(a, b)
        self.assertTrue(np.all(abs(iou(a, c) - iou(b, c)) <= margin + 1.0e-12))
        np.testing.assert_allclose(abs(iou(a, a) - iou(b, a)), margin)

    def test_bad_boxes(self):
        a = [0.0, 0.0, 20.0, 20.0]
        for b in [a, [2, 0, 2, 3], [0, 1, 3, -1]]:
            with self.assertRaises(ValueError):
                witness(a, b, 0.5)


if __name__ == "__main__":
    unittest.main()
