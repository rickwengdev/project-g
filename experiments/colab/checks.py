"""Regression tests for the differentiable and deployable paths; no cloud requests."""

import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import onnx
import torch

from experiments.frontier.runtime import Session

from .audit import SOURCE, structural
from .graph import DetectorGraph
from .train import ContrastGate, locations, match, priors, project_pair


class TrainingContract(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(2)
        torch.manual_seed(83)

    def test_converted_outputs(self):
        net = DetectorGraph(SOURCE)
        x = torch.randn(1, 3, 640, 640) * 0.35
        expected = Session("scrfd34plain", 640, False, file=SOURCE).run(x.numpy())
        with torch.no_grad():
            result = net(x)
            for r, s in zip(result, expected, strict=True):
                np.testing.assert_allclose(r.numpy(), s, rtol=3e-5, atol=3e-5)
            batch = net(x.repeat(2, 1, 1, 1))
            for r, p in zip(result, batch, strict=True):
                self.assertEqual(p.shape[0], 2)
                torch.testing.assert_close(p[0], r[0], atol=5e-5, rtol=5e-5)

    def test_fold_and_search(self):
        net = DetectorGraph(SOURCE, branches=True)
        with torch.no_grad(), TemporaryDirectory() as tmp:
            dest = Path(tmp) / "export.onnx"
            net.export(dest)
            self.assertEqual(dest.read_bytes(), SOURCE.read_bytes())
            net.direct.normal_(std=0.0001)
            net.near.normal_(std=0.0001)
            x = torch.randn(1, 3, 640, 640) * 0.3
            for choice in [(1, 1, 1), (2, 1, 1), (1, 2, 1), (1, 1, 2)]:
                net.dilation = choice
                explicit = net(x, explicit_branches=True)
                net.export(dest)
                self.assertEqual(structural(dest, choice)["budget"]["conv_mac"], 44875673600)
                real = Session("scrfd34plain", 640, False, file=dest).run(x.numpy())
                for p, q in zip(real, explicit, strict=True):
                    np.testing.assert_allclose(p, q.numpy(), atol=4.0e-5, rtol=4.0e-5)
            with self.assertRaises(ValueError):
                structural(dest, [1, 1, 1])
            m = onnx.load(dest)
            m.graph.node[0].name = "bad"
            onnx.save(m, dest)
            with self.assertRaises(ValueError):
                structural(dest, [1, 1, 2])

    def test_all_gradients(self):
        net = DetectorGraph(SOURCE, branches=True)
        scores, boxes, taps = net(torch.randn(1, 3, 640, 640), taps=True)
        self.assertEqual(len(taps), 3)
        self.assertEqual(tuple(scores.shape), (1, 16800))
        self.assertEqual(tuple(boxes.shape), (1, 16800, 4))
        (scores.mean() + boxes.mean()).backward()
        self.assertTrue(
            all(
                p.grad is not None and torch.isfinite(p.grad).all()
                for p in net.parameters()
                if p.requires_grad
            )
        )

    def test_pcgrad(self):
        a = [torch.tensor([1.0, 0.0])]
        b = [torch.tensor([-1.0, 1.0])]
        m, cos = project_pair(a, b)
        self.assertLess(cos, 0)
        self.assertGreaterEqual(m[0] @ a[0], 0)
        self.assertGreaterEqual(m[0] @ b[0], 0)
        n, _ = project_pair(a, a)
        torch.testing.assert_close(a[0], n[0])
        base, _ = project_pair(a, b, False)
        torch.testing.assert_close(base[0], torch.tensor([0.0, 0.5]))

    def test_trainer_coordinates(self):
        grid = priors("cpu")
        self.assertEqual(tuple(grid.shape), (16800, 3))
        b = locations(torch.ones((1, 2, 4)), grid[10:12])
        torch.testing.assert_close(b[0, 0], torch.tensor([32.0, -8.0, 48.0, 8.0]))
        gt = b[:, :1]
        keep = torch.ones((1, 1), dtype=torch.bool)
        iou, mask, _, _ = match(b, gt, keep, torch.ones(1))
        self.assertTrue(mask.all() and (iou == 1.0).all())
        _, mask, _, _ = match(b, gt, ~keep, torch.ones(1))
        self.assertFalse(mask.any())
        iou, mask, _, _ = match(b, gt * 0, ~keep, torch.ones(1))
        self.assertTrue(mask.all() and (iou == 0.0).all())

    def test_gate(self):
        net = ContrastGate()
        x = torch.randn(2, 64, 512)
        ids = torch.arange(64).expand(2, -1)
        self.assertTrue((net(x, ids) == 0).all())
        net(x, ids).mean().backward()
        self.assertGreater(net.out.weight.grad.norm(), 0)
