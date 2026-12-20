"""Regression tests for the differentiable and deployable paths; no cloud requests."""

import json
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch
from zipfile import ZipFile

import numpy as np
import onnx
import torch

from experiments.frontier.runtime import Session

from .audit import OUT, ROOT, SOURCE, STUDENT, structural
from .graph import DetectorGraph
from .train import ContrastGate, locations, match, priors, project_pair


class TrainingContract(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(2)
        torch.manual_seed(83)

    def test_t4_artifact(self):
        from app import DetectionOnly
        from dataset import decode
        from experiments.direction.base import KEY
        from experiments.single.cache import tensor
        from experiments.single.dataset import VAL, names

        from .benchmark import verify

        verify()
        result = json.loads((OUT / "training.json").read_text())
        self.assertEqual(result["device"], "cuda")
        self.assertEqual(result["steps"], len(result["history"]))
        self.assertEqual(result["conflicts"], sum(v["cosine"] < 0 for v in result["history"]))
        self.assertEqual(result["dilation"], min(result["search"], key=lambda r: r["value"])["dilation"])
        budget = structural(STUDENT, result["dilation"])
        self.assertTrue(
            budget["classification_changed"]
            and budget["regression_changed"]
            and budget["backbone_changed"]
        )
        with ZipFile(VAL) as z:
            im = decode(z.read("WIDER_val/images/" + names("val")[1]))
        x, _ = tensor(im)
        real = Session(KEY, 640, False, file=STUDENT).run(x)
        with torch.no_grad():
            check = DetectorGraph(STUDENT, dilation=result["dilation"])(torch.from_numpy(x))
        for v, y in zip(real, check, strict=True):
            np.testing.assert_allclose(v, y, atol=4e-5, rtol=4e-5)
        pipe = DetectionOnly(KEY, "joint", 0.5, False)
        with patch.object(pipe.det.net, "run", wraps=pipe.det.net.run) as run:
            results = pipe.analyze(im)
            self.assertEqual(run.call_count, 1)
            self.assertTrue(all(set(r) == {"box_xyxy", "detection"} for r in results))
            self.assertGreater(len(results), 1)
        with self.assertRaises(ValueError):
            DetectionOnly("scrfd10", "joint", 0.5, False)

    def test_no_prior_images(self):
        from experiments.robust.data import ROOT as previous
        from experiments.robust.data import old_split

        oi = json.loads((ROOT / "oi.json").read_text())
        uf = json.loads((ROOT / "ufdd.json").read_text())
        self.assertEqual(len(oi), 768)
        self.assertEqual(len(uf), 768)
        for panel in ("oi", "extra"):
            old = json.loads((previous / (panel + ".json")).read_text())
            self.assertFalse(set(old.keys()) & set(oi.keys()))
            self.assertFalse(set(old.values()) & set(oi.values()))
        past = set(json.loads((previous / "new.json").read_text()).values())
        for part in ("fit", "dev"):
            past.update(old_split(part)[0].values())
        self.assertFalse(past & set(uf.values()))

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
