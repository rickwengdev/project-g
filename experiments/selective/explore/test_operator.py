"""Small, image-free numerical tests for the set-to-box transform."""

import unittest

import numpy as np

from . import features, operator, pool


def example():
    x = np.array(
        [[8, 15, 12, 13, 0.75], [56, 6, 19, 21, 0.83], [100, 57, 10, 12, 0.1]], "f"
    )
    a = pool.annotate(x, 0, 0, 0, 1, (0, 0, 120, 95))
    b = pool.annotate(x + np.array([1, 0, -1, 1, 0.08]), 1, 1, 1, 2, (0, 0, 120, 95))
    return np.vstack((a, b))


class Dynamic(unittest.TestCase):
    def test_members(self):
        t = features.make(example(), 120, 95)
        self.assertEqual(len(t.base), 3)
        self.assertEqual(len(t.obs), 6)
        self.assertTrue(np.array_equal(np.bincount(t.ix), [2] * 3))
        self.assertEqual(t.obs.shape[1], len(features.OBS))

    def test_offsets(self):
        a = example()
        b = features.offsets(a[:3], a[3:])
        np.testing.assert_allclose(features.apply(a[:3], b), a[3:, :4], atol=1e-5)
        np.testing.assert_array_equal(features.apply(a[:3], b * 0), a[:3, :4])

    def test_duplicates(self):
        t = features.make(example(), 120, 95)
        boxes = t.base[:, :4].copy()
        truth = features.targets(t, (boxes, np.array([True, False, True])))
        self.assertEqual(truth[1, 4], 0)
        np.testing.assert_allclose(truth[[0, 2], 5], 1)

    def test_blank(self):
        self.assertEqual(
            operator.fuse(np.empty((0, 14), "f"), 120, 95, {}).shape, (0, 5)
        )
        x = example()
        x[:, 4] = np.nan
        with self.assertRaises(ValueError):
            features.make(x, 120, 95)

    def test_network(self):
        from torch import manual_seed

        from . import learn

        manual_seed(504)
        t = features.make(example(), 120, 95)
        net = learn.SetOperator()
        batched, cut = features.combine([t, t])
        z = net(*learn.inputs(batched))
        got = operator.infer(t, learn.parameters(net))
        for a, b in zip(z, got, strict=True):
            np.testing.assert_allclose(a.detach().numpy()[: cut[1]], b, atol=2.0e-6)
        target = features.targets(batched, (t.base[:, :4], np.ones(3, bool)))
        loss, info = learn.loss(
            z,
            learn.torch.from_numpy(target),
            learn.torch.from_numpy(batched.base[:, 2:4]),
        )
        loss.backward()
        self.assertTrue(
            all(
                p.grad is not None and learn.torch.isfinite(p.grad).all()
                for p in net.parameters()
            )
        )
        self.assertTrue(np.isfinite(info.numpy()).all())
        pred = operator.fuse(example(), 120, 95, learn.parameters(net))
        for seed in range(6):
            order = np.random.default_rng(seed).permutation(6)
            q = operator.fuse(example()[order], 120, 95, learn.parameters(net))
            np.testing.assert_allclose(pred, q, rtol=1.0e-5)


if __name__ == "__main__":
    unittest.main()
