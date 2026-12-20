"""Synthetic training checks, independent of real images and labels."""

import unittest

import numpy as np
import torch

from ..common import ROOT
from . import images, targets, train


def synthetic(n=12):
    rng = np.random.default_rng(25)
    return [
        (
            rng.integers(0, 255, (160 + 3 * i, 190, 3), dtype="u1"),
            np.array([[5, 3, 11, 17], [70, 50, 128, 127], [120, 118, 140, 156]], "f"),
        )
        for i in range(n)
    ]


class Source(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(2)
        torch.manual_seed(25)

    def test_boxes(self):
        a = np.array([[8, 5, 18, 19], [20, 20, 54, 55], [190, 200, 430, 600]], "f")
        for t in targets.match([np.repeat(a, 2, axis=0)]):
            self.assertEqual(len(t[:, :4].unique(dim=0)), len(t))
            self.assertTrue((t[:, 4:6] >= -0.5).all() and (t[:, 4:6] <= 1.5).all())
        blank = np.empty((0, 4), "f")
        self.assertEqual(sum(map(len, targets.match([blank]))), 0)
        with self.assertRaises(ValueError):
            targets.match([np.array([[1, 2, -1, 3]], "f")])

    def test_render(self):
        src = synthetic()
        z, t = images.batch(src, len(src), [0, 1], 13, 0.3)
        self.assertTrue(torch.equal(z, images.batch(src, len(src), [0, 1], 13, 0.3)[0]))
        v, q = images.batch(src, len(src), [0, 1], None, 0.0)
        self.assertEqual(len(q[0]), 3)
        np.testing.assert_allclose(
            q[0][0],
            [5 * 640 / 190, 3 * 539 / 160 + 50, 11 * 640 / 190, 17 * 539 / 160 + 50],
            atol=1e-5,
        )
        self.assertTrue(0 <= z.min() and z.max() <= 255)
        self.assertEqual(v.shape, z.shape)
        self.assertEqual(len(t), 3)

    def test_monitor(self):
        p = np.array([[10, 11, 10, 12, 0.9, 0.99], [10, 11, 10, 12, 0.8, 0.99]], "f")
        g = np.array([[5, 5, 15, 17]], "f")
        records, n = train.outputs(p, g)
        self.assertEqual(len(records), 1)
        self.assertEqual(records[0][1], 1)
        self.assertEqual(n, 1)

    def test_grad(self):
        net = train.Network(ROOT / "retrain" / "yv2.structure.gz", clean=True)
        ema = train.make_ema(net)
        self.assertEqual(len(train.ema_pair(ema)), 489)
        opt = train.optimizer(net, 0.0001, False)
        src = synthetic()
        z, t = images.batch(src, len(src), [0, 2], 5, 0.5)
        x = images.prepare(z, "cpu", True)
        costs = []

        def hook(layer, inputs, out):
            costs.append(
                layer.weight.numel() * out.numel() // (len(x) * layer.weight.shape[0])
            )

        for m in net.modules():
            if isinstance(m, (torch.nn.Linear, torch.nn.Conv2d)):
                m.register_forward_hook(hook)
        loss, terms = targets.objective(net(x), t, 0.25)
        print("loss", terms.tolist(), "mac", sum(costs))
        self.assertEqual(sum(costs), 10368270592)
        loss.backward()
        self.assertTrue(
            all(
                p.grad is not None and torch.isfinite(p.grad).all()
                for p in net.parameters()
            )
        )
        opt.step()
        torch._foreach_lerp_(train.ema_pair(ema), train.ema_pair(net), 0.5)
        self.assertTrue(all(torch.isfinite(p).all() for p in ema.parameters()))


if __name__ == "__main__":
    unittest.main()
