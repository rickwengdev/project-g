"""Structural, numerical, feature, target and blind-protocol regression tests."""

import json
import unittest
from itertools import product
from unittest.mock import patch
from zipfile import ZipFile

import numpy as np
from onnx import numpy_helper as onnx_array

from app import DetectionOnly
from dataset import decode
from experiments.frontier.runtime import Session
from experiments.single.audit import budget, verify_graph
from experiments.single.cache import flatten, tensor
from experiments.single.dataset import VAL, names
from experiments.single.head import CELLS, fold, layout, load_graph
from experiments.single.head import decode as decode_cells

from .data import ROOT, old_split, ufdd_truth
from .evaluate import factorial, read
from .head import KEY, ZERO, compose, geometry, motion
from .infer import model
from .learn import pairs
from .lock import verify
from .replay import project


def example():
    with ZipFile(VAL) as z:
        return decode(z.read("WIDER_val/images/" + names("val")[1]))


class RobustRanking(unittest.TestCase):
    def test_controls(self):
        routes = json.loads((ROOT / "routing.json").read_text())
        self.assertEqual(len(routes), 25)
        for g, h, q, d in product((0, 1), repeat=4):
            self.assertEqual(routes[f"g{g}h{h}q{q}d{d}"], [f"h{h}q{q}d{d}", g])
        with np.load(ROOT / "frozen.npz") as f:
            self.assertEqual(f["h1q1d1"].shape, (2, 514))
            for control in (
                "h0q1d1",
                "h1q0d1",
                "h1q1d0",
                "pooled",
                "no_strata",
                "center_only",
                "pointwise",
            ):
                self.assertFalse(np.array_equal(f[control], f["h1q1d1"]))

    def test_graph(self):
        stock = load_graph(KEY)
        previous = fold(KEY, motion())
        self.assertEqual(budget(stock)["conv_mac"], 44875673600)
        self.assertEqual(compose(ZERO, False), stock)
        self.assertEqual(compose(ZERO), previous)
        self.assertEqual(len(previous.graph.output), 6)
        with np.load(ROOT / "frozen.npz") as f:
            deployed = compose(f["h1q1d1"])
            self.assertEqual(deployed.SerializeToString(), (ROOT / "robust.onnx").read_bytes())
            self.assertEqual(
                compose(f["h1q1d1"], False).SerializeToString(), (ROOT / "rank_only.onnx").read_bytes()
            )
        changed = verify_graph(previous, deployed)
        self.assertEqual(set(changed), {"bbox_head.stride_cls.0.weight", "bbox_head.stride_cls.0.bias"})
        self.assertEqual(budget(stock), budget(deployed))
        with self.assertRaises(ValueError):
            compose(np.zeros((1, 514)))
        bad = ZERO.copy()
        bad[1, 0] = np.nan
        with self.assertRaises(ValueError):
            compose(bad)

    def test_kernel_formula(self):
        rng = np.random.default_rng(8324)
        x = rng.standard_normal((6, 256, 3, 3))
        x[0, :, :, 0] = 0
        x[1, :, 0, :] = 0
        mid = x[:, :, 1, 1]
        ctx = (x[:, :, 1, 0] + x[:, :, 0, 1] + x[:, :, 1, 2] + x[:, :, 2, 1]) * 0.25 - mid

        def logits(m):
            (head, *_), _ = layout(m)
            w, b = head[0]
            arrays = {n.name: onnx_array.to_array(n) for n in m.graph.initializer if n.name in (w, b)}
            return x.reshape(6, -1) @ arrays[w].reshape(2, -1).T + arrays[b]

        s = logits(load_graph(KEY))
        with np.load(ROOT / "frozen.npz") as f:
            k = f["h1q1d1"]
        expected = (
            s * (1 + k[:, 512].astype("d")) + k[:, 513] + np.column_stack((mid, ctx)) @ k[:, :512].T
        )
        np.testing.assert_allclose(logits(compose(k)), expected, atol=1e-6, rtol=1e-6)

    def test_exact_replay(self):
        x, params = tensor(example())
        out = Session(KEY, 640, False, file=ROOT / "training.onnx").run(x)
        with np.load(ROOT / "frozen.npz") as f:
            k = f["h1q1d1"]
        raw, s = project(out, k[None])
        _, scales = layout(load_graph(KEY))
        motion_net = model("motion", False)
        robust_net = model("robust", False)
        localized = flatten(motion_net.net.run(x))
        deployed = flatten(robust_net.net.run(x))
        np.testing.assert_array_equal(localized[:, 2:10], deployed[:, 2:10])
        np.testing.assert_allclose(raw[:, :2], localized[:, :2], atol=1e-6)
        np.testing.assert_allclose(s[0], deployed[:, :2], atol=2e-6)
        np.testing.assert_allclose(
            geometry(raw, CELLS, scales, motion())[:, 2:], deployed[:, 2:10], atol=2e-5
        )
        self.assertGreater(len(decode_cells(deployed, CELLS, params)), 1)

    def test_model_integration(self):
        img = example()
        for tag in ("robust", "motion", "rank_only", "protected"):
            pipe = DetectionOnly(KEY, tag, 0.5, False)
            with patch.object(pipe.det.net, "run", wraps=pipe.det.net.run) as call:
                result = pipe.analyze(img)
                self.assertEqual(call.call_count, 1)
                self.assertGreater(len(result), 1)
                self.assertEqual(set(result[0]), {"box_xyxy", "detection"})
        with self.assertRaises(ValueError):
            DetectionOnly("scrfd10", "robust", 0.5, False)

    def test_factorial(self):
        arms = {
            f"g{g}h{h}q{q}d{d}": np.ones((20, 1)) * (0.4 + 0.01 * g - 0.02 * h + 0.1 * q + 0.005 * d)
            for g, h, q, d in product((0, 1), repeat=4)
        }
        effects = factorial(arms, ["overall"])
        np.testing.assert_allclose([v["overall"]["pp"] for v in effects.values()], [1, -2, 10, 0.5])

    def test_pair_target_and_weight(self):
        d = np.zeros((120, 518), "f")
        d[60:, 515] = 1
        d[60:90, 514] = 0.8
        d[90:, 514] = 0.55
        d[:30, 516] = 1
        a, b, w = pairs(d, True, True, 83)
        self.assertTrue(np.all(d[a, 514] > d[b, 514]))
        self.assertTrue(np.any(d[b, 515] == 1))
        self.assertAlmostEqual(float(w.sum()), 1.0, places=5)
        self.assertTrue((w > 0).all())

    def test_exploratory_weight_lock(self):
        from .follow import LOCK, manifest

        self.assertEqual(manifest(), json.loads(LOCK.read_text()))
        main = json.loads((ROOT / "oi.json").read_text())
        extra = json.loads((ROOT / "extra.json").read_text())
        self.assertEqual(len(extra), 1024)
        self.assertFalse(set(main.values()) & set(extra.values()))
        import onnx

        baseline = onnx.load(ROOT / "motion.onnx")
        for variant in ("protected", "no_shield", "no_prior", "prior_only", "no_both"):
            changes = verify_graph(baseline, onnx.load(ROOT / (variant + ".onnx")))
            self.assertTrue(all("stride_cls" in n for n in changes))
        self.assertEqual(len(onnx.load(ROOT / "protected.onnx").graph.output), 6)

    def test_screening(self):
        prior = set()
        for part in ("fit", "dev"):
            files, obj = old_split(part)
            prior.update(files.values())
            gt = ufdd_truth(files, obj)
            self.assertTrue(any(len(b) == 0 for b, _ in gt.values()))
        new = json.loads((ROOT / "new.json").read_text())
        self.assertEqual(len(new), 1024)
        self.assertFalse(prior.intersection(new.values()))
        self.assertEqual(len(json.loads((ROOT / "oi.json").read_text())), 1200)
        self.assertEqual(len(verify()), 64)

    def test_immutable_score_file(self):
        with (
            patch("experiments.robust.evaluate.digest", return_value="wrong"),
            self.assertRaises(ValueError),
        ):
            read("wider", "robust")
