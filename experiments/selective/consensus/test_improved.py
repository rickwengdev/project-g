"""Independent numerical checks of the public development fusion implementation."""

import unittest

import numpy as np
from scipy.special import expit, logit

from .improved import DEFAULTS, fuse, solve
from .test_fusion import example


def single(rows):
    """Reference for one perfectly aligned cluster, one row per model."""
    a = np.asarray(rows, dtype="d")
    j = a[:, 6].astype(int)
    z = DEFAULTS
    score = a[:, 4]
    shape = a[:, 2:4]
    x = a[:, :2] + shape / 2
    x[:, 0] -= z[5] * np.clip((96.0 - np.sqrt(shape.prod(1))) / 40.0, 0.0, 1.0)
    x[:, 1] += z[6 + j]
    pix = np.sqrt(shape.prod(1)) * a[:, 8]
    quality = score * np.array([1.0, 0.9, 0.7, 0.9])[j]
    sigma = (0.030 + 1.12 / pix) * (1 + np.maximum(0.0, pix - 165) / 430.0)
    weights = quality ** z[0] * np.array([z[3], 1.0, z[4], 1.0])[j] / sigma ** z[2]
    shape = shape + np.column_stack([z[10 + j], z[14 + j]]) + z[18]
    wh = np.exp(np.average(np.log(shape), axis=0, weights=weights))
    xy = np.average(x, axis=0, weights=weights) - wh * 0.5
    corrected = score * np.where(j == 0, 1.0, z[18 + j] * (1 - z[22] * (1 - score)))
    agreement = corrected ** z[23]
    rho = agreement.sum() - agreement[corrected.argmax()]
    probability = 1 - (1 - corrected.max()) * np.exp(-rho * z[25])
    prior = z[26] * np.log(np.clip(np.sqrt(wh.prod()), 8, 80) / 24)
    return np.r_[xy, wh, expit(z[29] * (logit(probability) + prior))]


class Improved(unittest.TestCase):
    def test_four_rows_reference(self):
        rows = [
            example(20, i, model=i, p=v) for i, v in enumerate([0.86, 0.76, 0.61, 0.64])
        ]
        actual = fuse(rows, 256, 256)
        self.assertEqual(len(actual), 1)
        np.testing.assert_allclose(actual[0], single(rows), atol=3e-6, rtol=1e-6)

    def test_resize_rounding(self):
        width, height = 93, 91
        s = 0.625
        setup = [example(18, 0, scale=s, crop=(0, 0, width, height))]
        original = np.array([18, 20, 20, 20])
        ratio = np.tile(np.array([width, height]) * s, 2)
        ratio /= np.round(ratio)
        a = solve(setup, width, height, disable=("x", "y", "size"))
        np.testing.assert_allclose(a[0, :4], original * ratio, atol=3e-6)
        b = solve(setup, width, height, disable=("x", "y", "size", "resize"))
        np.testing.assert_allclose(b[0, :4], original, atol=3e-6)

    def test_direction_ablation(self):
        rows = [example(22, 0, p=0.97), example(18, 1, p=0.40, flip=1)]
        a = solve(rows, 256, 256, disable=("x", "y", "size"))
        b = solve(rows, 256, 256, disable=("x", "y", "size", "orientation"))
        self.assertAlmostEqual(a[0, 0], 20, places=5)
        self.assertGreater(abs(b[0, 0] - 20), 0.7)

    def test_same_source_replication(self):
        a = fuse([example(30)], 256, 256)
        b = fuse([example(30, n) for n in range(10)], 256, 256)
        np.testing.assert_allclose(a, b, atol=1e-5, rtol=0)

    def test_permutation(self):
        rng = np.random.default_rng(8823)
        rows = []
        for j in range(8):
            for x in [5, 15, 36, 72, 103]:
                rows.append(
                    example(
                        x + rng.uniform(-1, 1),
                        j,
                        model=j // 2,
                        p=rng.uniform(0.25, 0.92),
                        flip=j % 2,
                    )
                )
        a = np.asarray(rows, dtype="f")
        saved = a.copy()
        baseline = fuse(a, 256, 256)
        self.assertEqual(baseline.shape, (5, 5))
        for _ in range(20):
            np.testing.assert_array_equal(
                fuse(a[rng.permutation(len(a))], 256, 256), baseline
            )
        np.testing.assert_array_equal(saved, a)

    def test_tiny_clipped_and_empty(self):
        for array in [[], np.empty((0, 14)), [example(-90)], [example(2, w=0)]]:
            self.assertEqual(fuse(array, 256, 256).shape, (0, 5))
        data = [example(20, 2, w=0.04, h=0.03), example(40, 0, stride=0, w=4, h=5)]
        b = fuse(data, 256, 256)
        self.assertTrue(np.all(b[:, 2:4] > 0))
        self.assertTrue(np.isfinite(b).all())

    def test_bad_data(self):
        for rows in [
            np.empty((11, 5)),
            [example(10, stride=2**30)],
            [example(10, model=np.inf)],
            [example(3, p=2)],
            [example(5, flip=-1)],
        ]:
            with self.assertRaises(ValueError):
                fuse(rows, 256, 256)
        with self.assertRaises(ValueError):
            solve([example(0)], 256, 256, parameters=np.array([]))

    def test_capacity(self):
        data = [
            example(
                10 + 20 * (j % 32),
                v,
                y=12 + 20 * (j // 32),
                w=8,
                h=10,
                model=v,
                crop=(0, 0, 680, 510),
            )
            for v in range(4)
            for j in range(750)
        ]
        result = fuse(data, 680, 510)
        self.assertEqual(result.shape, (750, 5))
        self.assertEqual(result.dtype, np.float32)
        self.assertTrue(np.all(np.diff(result[:, 4]) <= 0))


if __name__ == "__main__":
    unittest.main()
