"""Synthetic, label-independent geometry controls for view association."""

import unittest

import numpy as np

from .fusion import fuse, solve


def example(
    x,
    v=0,
    *,
    y=20,
    w=20,
    h=20,
    p=0.8,
    model=0,
    flip=0,
    scale=1,
    crop=(0, 0, 256, 256),
    stride=8,
):
    return [x, y, w, h, p, v, model, flip, scale, *crop, stride]


def signed_pairs(errors=(1, 1, 1, 1), query=1):
    items = []
    for i, d in enumerate(errors):
        x = 18.0 + i * 40.0
        items.extend([example(x + d, 0), example(x - d, 1, p=0.35, flip=1)])
    items.append(example(210 + query, 0, p=0.64))
    return items


def mirror(rows):
    a = np.asarray(rows, dtype="f").copy()
    a[:, 0] = 256.0 - (a[:, 0] + a[:, 2])
    a[:, 7] = 1 - a[:, 7]
    a[:, 9], a[:, 11] = 256.0 - a[:, 11], 256.0 - a[:, 9]
    return a


class Geometry(unittest.TestCase):
    def test_shape_and_empty(self):
        for rows in [[], np.empty((0, 14)), [example(290)], [example(1, w=0)]]:
            out = fuse(rows, 256, 256)
            self.assertEqual(out.shape, (0, 5))
            self.assertEqual(out.dtype, np.float32)
        out = fuse([example(15, p=0.15), example(55, p=0.91)], 256, 256)
        self.assertEqual(out.shape, (2, 5))
        self.assertTrue(np.all(np.diff(out[:, 4]) <= 0))
        self.assertTrue(out.flags.c_contiguous)

    def test_invalid(self):
        for rows in [
            [example(10), example(12, scale=2)],
            [example(0, scale=0)],
            [example(10, flip=3)],
            [example(np.nan)],
            [example(10, stride=-1)],
            [example(1, p=2)],
            np.zeros((2, 5)),
        ]:
            with self.assertRaises(ValueError):
                fuse(rows, 256, 256)
        with self.assertRaises(ValueError):
            fuse([], 0, 1)

    def test_identity_and_clip(self):
        row = example(23.75, p=0.36, stride=0)
        np.testing.assert_allclose(fuse([row], 256, 256)[0], row[:5])
        np.testing.assert_allclose(
            fuse([example(-5)], 256, 256)[0], [0, 20, 15, 20, 0.8]
        )
        out = fuse(
            [example(10, p=0.73), example(10, p=0.61), example(10, p=0.73)], 256, 256
        )
        np.testing.assert_allclose(out, [[10, 20, 20, 20, 0.73]])

    def test_permutation(self):
        a = np.asarray(
            signed_pairs() + [example(17, 3, model=1), example(19, 6, model=2)],
            dtype="f",
        )
        original = a.copy()
        rng = np.random.default_rng(1444)
        expected = fuse(a, 256, 256)
        for _ in range(20):
            np.testing.assert_array_equal(
                fuse(a[rng.permutation(len(a))], 256, 256), expected
            )
        np.testing.assert_array_equal(a, original)

    def test_opposite_view_and_different_scale(self):
        data = [
            example(22, 0, scale=0.5, p=0.99),
            example(19.5, 1, flip=1, scale=2, p=0.36),
        ]
        result, record = solve(data, 256, 256)
        self.assertEqual(record["paired"], 2)
        self.assertAlmostEqual(result[0, 0], 20.0, places=5)
        self.assertGreater(
            abs(solve(data, 256, 256, direction=False)[0][0, 0] - 20.0), 0.3
        )

    def test_transfer_and_refusal(self):
        data = signed_pairs()
        a, record = solve(data, 256, 256)
        self.assertEqual(record["transferred"], 1)
        self.assertAlmostEqual(a[:, 0].max(), 210.0)
        self.assertAlmostEqual(
            solve(data, 256, 256, transfer=False)[0][:, 0].max(), 211.0
        )
        _, record = solve(signed_pairs((1, 1, -1, -1)), 256, 256)
        self.assertEqual(record["transferred"], 0)
        _, record = solve(signed_pairs((1, 1, 1)), 256, 256)
        self.assertEqual(record["transferred"], 0)

    def test_no_transfer_across_models_or_heads(self):
        rows = signed_pairs()
        rows[-1] = example(211, 2, p=0.5, model=2)
        rows.append(example(211, 3, p=0.55, y=70, stride=32))
        boxes, record = solve(rows, 256, 256)
        self.assertEqual(record["transferred"], 0)
        self.assertEqual(sum(boxes[:, 0] == 211), 2)

    def test_flip_equivariance(self):
        a = np.asarray(
            signed_pairs()
            + [
                example(30, 2, y=92, model=1, crop=(35, 0, 160, 256)),
                example(30, 3, y=92, model=1),
            ],
            dtype="f",
        )
        left = fuse(a, 256, 256)
        right = fuse(mirror(a), 256, 256)
        right[:, 0] = 256.0 - (right[:, 0] + right[:, 2])
        np.testing.assert_allclose(
            left[np.argsort(left[:, 0])],
            right[np.argsort(right[:, 0])],
            atol=2e-5,
            rtol=1e-6,
        )

    def test_crop_edge_inequality(self):
        for partial in [
            (42, 0, 256, 256),
            (0, 0, 49, 256),
            (0, 32, 256, 256),
            (0, 0, 256, 26),
        ]:
            rows = [example(36, p=0.28), example(36, 1, crop=partial, p=0.98)]
            result = fuse(rows, 256, 256)
            self.assertEqual(len(result), 1)
            np.testing.assert_allclose(result[0, :4], [36, 20, 20, 20], atol=1e-6)
        # No donor reaches beyond the crop. Do not invent that part of the box.
        loc = fuse([example(36, crop=(42, 0, 256, 256))], 256, 256)
        np.testing.assert_allclose(loc[0, :4], [42, 20, 14, 20])

    def test_clique_vetoes_transitive_chain(self):
        items = [example(10, 0), example(18, 1), example(26, 2)]
        self.assertEqual(len(fuse(items, 256, 256)), 2)
        self.assertEqual(len(solve(items, 256, 256, cycle=False)[0]), 1)

    def test_complementary_fragments_need_full_witness(self):
        pair = [
            example(30, 1, crop=(0, 0, 40, 256)),
            example(30, 2, crop=(40, 0, 256, 256)),
        ]
        self.assertEqual(len(fuse(pair, 256, 256)), 2)
        data = [example(30, p=0.24), *pair]
        self.assertEqual(len(solve(data, 256, 256, seam=False)[0]), 2)
        restored, info = solve(data, 256, 256)
        self.assertEqual(info["seams_closed"], 1)
        np.testing.assert_allclose(restored[:, :4], [[30, 20, 20, 20]])

    def test_ambiguous_bridge(self):
        data = [
            example(10, 0),
            example(20, 0),
            example(10, 1),
            example(20, 1),
            example(15, 2, p=0.7),
        ]
        out, record = solve(data, 256, 256)
        self.assertEqual(record["bridges_removed"], 1)
        np.testing.assert_allclose(np.sort(out[:, 0]), [10, 20])
        # A single weak observation in an unrelated location must survive.
        self.assertEqual(len(fuse([*data, example(110, 2, p=0.19)], 256, 256)), 3)

    def test_distinct_in_one_view(self):
        rows = [example(24), example(26)]
        self.assertEqual(len(fuse(rows, 256, 256)), 2)

    def test_independent_support(self):
        alone = fuse([example(10)], 256, 256)[0]
        copies = fuse([example(10, v) for v in range(12)], 256, 256)[0]
        np.testing.assert_array_equal(alone, copies)
        other = fuse([example(10), example(10, 1, model=1)], 256, 256)[0]
        self.assertGreater(other[4], alone[4])
        self.assertLessEqual(other[4], 1.0)

    def test_order_ties(self):
        data = [example(120, p=0.5), example(35, p=0.5), example(86, p=0.5)]
        np.testing.assert_array_equal(fuse(data, 256, 256)[:, 0], [35, 86, 120])


class Counterexamples(unittest.TestCase):
    def test_no_covisibility(self):
        rows = [example(20), example(23, 1)]
        # Identical input can arise from one target with two localization
        # errors, or from two targets never observed together. Ours chooses one.
        self.assertEqual(len(fuse(rows, 256, 256)), 1)

    def test_even_component(self):
        p = fuse([example(22, 0, y=21), example(18, 1, flip=1, y=21)], 256, 256)
        np.testing.assert_allclose(p[0, :2], [20, 21])

    def test_local_bias_reversal(self):
        # Four matched objects follow the law. The unmatched object reverses it.
        d = signed_pairs(query=-1)
        one = solve(d, 256, 256, transfer=False)[0][:, 0].max()
        two = fuse(d, 256, 256)[:, 0].max()
        self.assertAlmostEqual(abs(one - 210), 1)
        self.assertAlmostEqual(abs(two - 210), 2)


if __name__ == "__main__":
    unittest.main()
