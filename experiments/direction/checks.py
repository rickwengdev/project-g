"""Regression tests without accessing blind labels."""

import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch
from zipfile import ZipFile

import numpy as np

from app import DetectionOnly
from dataset import decode
from experiments.single.audit import budget, verify_graph
from experiments.single.cache import flatten, tensor
from experiments.single.dataset import VAL, names
from experiments.single.head import CELLS, explicit, fold, identity, layout, load_graph
from experiments.single.plain import inverse

from .base import KEY, OUT, ROOT, digest, initial
from .followup import build, check, detector
from .infer import model
from .metrics import comparisons, external_sample
from .rivals import candidates
from .submission import record, test_names, txt, verify_zip


class DirectionalTests(unittest.TestCase):
    def test_reconstruct(self):
        check()
        with np.load(ROOT / "maps.npz") as f:
            np.testing.assert_array_equal(f["start"], initial())
            self.assertEqual(
                fold(KEY, f["selected"]).SerializeToString(), (ROOT / "selected.onnx").read_bytes()
            )
        with np.load(ROOT / "followup.npz") as f:
            for k, op in build().items():
                np.testing.assert_array_equal(f[k], op)
            self.assertEqual(
                fold(KEY, f["balanced"]).SerializeToString(), (ROOT / "balanced.onnx").read_bytes()
            )

    def test_architecture_and_channels(self):
        src = load_graph(KEY)
        self.assertEqual(budget(src)["conv_mac"], 44875673600)
        for file, arm in [("maps", "start"), ("maps", "selected"), ("followup", "balanced")]:
            with np.load(ROOT / f"{file}.npz") as f:
                mat = f[arm]
            verify_graph(src, fold(KEY, mat))
            np.testing.assert_array_equal(mat, np.repeat(mat[:1], 3, axis=0))
            np.testing.assert_equal(mat[:, 10:30], 0)
            np.testing.assert_equal(mat[:, 2:6, 6:10], 0)
            np.testing.assert_equal(mat[:, 6:10, 2:6], 0)
            np.testing.assert_equal(mat[:, 2:6, 1], 0)
            np.testing.assert_equal(mat[:, 6:10, 0], 0)
            self.assertEqual(len(fold(KEY, mat).graph.output), 6)

    def test_preserve_size(self):
        raw = np.random.default_rng(9).uniform(0.03, 0.96, (8400, 30)).astype("f")
        _, scales = layout(load_graph(KEY))
        with np.load(ROOT / "followup.npz") as f:
            motion = explicit(raw, CELLS, scales, f["motion_only"])
            final = explicit(raw, CELLS, scales, f["balanced"])

        def wh(arr):
            return arr[:, 2:10].reshape(-1, 2, 2).sum(1)

        np.testing.assert_array_equal(motion[:, :2], raw[:, :2])
        np.testing.assert_allclose(wh(raw), wh(final), atol=1.0e-6)
        np.testing.assert_array_equal(motion[:, 2:], final[:, 2:])
        self.assertGreater(np.max(np.abs(final[:, :2] - motion[:, :2])), 1.0e-5)
        with self.assertRaises(ValueError):
            inverse(folded_with_score_change())

    def test_real_output_matches_projection(self):
        with ZipFile(VAL) as z:
            img = decode(z.read("WIDER_val/images/" + names("val")[1]))
        x, _ = tensor(img)
        original = flatten(model("stock", False).net.run(x))
        _, scales = layout(load_graph(KEY))
        for file, arm in [("maps", "start"), ("maps", "selected"), ("followup", "balanced")]:
            with np.load(ROOT / f"{file}.npz") as f:
                out = explicit(original, CELLS, scales, f[arm])
            actual = flatten(detector(arm, False).net.run(x))
            np.testing.assert_allclose(actual[:, :2], out[:, :2], atol=1.0e-6)
            np.testing.assert_allclose(actual[:, 2:10], out[:, 2:10], atol=1.0e-5)

    def test_detector_command(self):
        with self.assertRaises(ValueError):
            DetectionOnly("scrfd10", "balanced", 0.5, False)
        with ZipFile(VAL) as z:
            img = decode(z.read("WIDER_val/images/" + names("val")[1]))
        for name in ("balanced", "start", "selected", "geometry"):
            pipe = DetectionOnly(KEY, name, 0.5, False)
            with patch.object(pipe.det.net, "run", wraps=pipe.det.net.run) as fn:
                result = pipe.analyze(img)
                self.assertGreater(len(result), 1)
                self.assertEqual(fn.call_count, 1)
                self.assertEqual(set(result[0]), {"box_xyxy", "detection"})

    def test_external_false_positives_and_duplicate_boxes(self):
        gt = {
            "empty": (np.empty((0, 4)), np.empty(0, bool)),
            "target": (np.array([[0.0, 0, 70, 70]]), np.array([True])),
        }
        preds = {
            "empty": np.array([[0.0, 0, 70, 70, 0.99]]),
            "target": np.array([[0.0, 0, 70, 70, 0.8], [0, 0, 70, 70, 0.6]]),
        }
        values = external_sample(preds, gt, {"empty": 0, "target": 1}, np.ones((80, 2)))
        np.testing.assert_allclose(values, 0.5)
        del preds["empty"]
        with self.assertRaises(ValueError):
            external_sample(preds, gt, {}, np.ones((80, 2)))

    def test_normalized_labels_and_empty_images(self):
        from .metrics import independent
        from .units import pixels

        n = 12
        one = (np.array([[0.25, 0.25, 0.5, 0.5]]), np.array([True]))
        gt = {str(i): one for i in range(n)}
        pred = {str(i): np.array([[96.0, 96.0, 192.0, 192.0, 0.9]]) for i in range(n)}
        gs = pixels(gt)
        np.testing.assert_array_equal(gs["0"][0], [[96.0, 96.0, 192.0, 192.0]])
        with self.assertRaises(ValueError):
            pixels(gs)
        with patch("experiments.direction.metrics.bootstrap", return_value=np.ones((80, n))):
            result = independent([("stock", pred), ("selected", pred)], gt, True)
            converted = independent([("stock", pred), ("selected", pred)], gs, True, normalized=False)
        self.assertEqual(result, converted)
        self.assertEqual(result["targets"], [n] * 4)
        self.assertEqual(result["results"]["stock"]["height50"]["ap"], 1.0)
        self.assertEqual(gt["0"][0][0, 0], 0.25)

    def test_family_gate(self):
        control = np.full((1001, 3), 0.8)
        selected = control + 0.002
        # 2% is below the marginal 2.5% quantile, but above the
        # simultaneous one-sided 5% / 3 level.
        selected[1:21, 1] = 0.79
        report = comparisons({"stock": control, "selected": selected}, ("a", "b", "c"), ["stock"])
        self.assertTrue(report["all_positive"])
        self.assertGreater(report["results"]["stock"]["b"]["ci95_pp"][0], 0)
        self.assertFalse(report["all_simultaneous_lower_positive"])
        selected[17:21, 1] = 0.802
        report = comparisons({"stock": control, "selected": selected}, ("a", "b", "c"), ["stock"])
        self.assertTrue(report["all_simultaneous_lower_positive"])

    def test_runtime_shapes(self):
        v5 = [np.full((1, 3, n, n, 6), -20.0, "f") for n in (80, 40, 20)]
        v5[0][0, 0, 0, 0] = 0
        np.testing.assert_allclose(candidates(v5), np.array([[4.0, 4.0, 4.0, 5.0, 0.25]]))
        v11 = np.zeros((1, 5, 8400), "f")
        v11[0, :, 5] = [5.0, 5.0, 6.0, 6.0, 0.86]
        np.testing.assert_allclose(candidates([v11]), [[5.0, 5.0, 6.0, 6.0, 0.86]])

    def test_archive(self):
        names = test_names()[:2]
        self.assertEqual(len(test_names()), 16097)
        with tempfile.TemporaryDirectory() as folder:
            p = Path(folder) / "test.zip"
            with ZipFile(p, "w") as f:
                for name, rows in zip(
                    names, [np.zeros((0, 5)), np.array([[2, 2, 70, 70, 0.9]])], strict=True
                ):
                    f.writestr(txt(name), record(name, rows))
            self.assertEqual(verify_zip(p, names)["empty"], 1)
            with self.assertRaises(ValueError):
                verify_zip(p, names[::-1])
        with self.assertRaises(ValueError):
            record("sample", np.array([[0.0, 0, -2.0, 3.0, 0.2]]))

    def test_source_and_primary(self):
        for key in ("start", "selection", "geometry"):
            metadata = json.loads((OUT / f"{key}.json").read_text())
            name = "selected" if key == "selection" else key
            self.assertEqual(digest(ROOT / f"{name}.onnx"), metadata.get("export", metadata)["sha256"])
        self.assertAlmostEqual(
            json.loads((OUT / "start.json").read_text())["ap"]["hard"] * 100, 85.576, places=3
        )


def folded_with_score_change():
    mat = np.stack([identity()] * 3)
    mat[:, -1, 0] = 0.01
    return mat
