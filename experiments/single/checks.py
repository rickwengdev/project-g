"""Regression checks for pretrained source layouts and fitted local model exports."""

import hashlib
import json
import unittest
from unittest.mock import patch
from zipfile import ZipFile

import numpy as np
from scipy.optimize import check_grad

from app import DetectionOnly, draw
from dataset import decode
from experiments.frontier.collect import Detector

from .audit import budget, numerical, verify_graph
from .cache import flatten, tensor
from .dataset import LOCAL, OUT, VAL, names
from .deploy import artifact
from .head import CELLS, explicit, fold, identity, layout, load_graph
from .head import decode as replay
from .learn import mirror
from .margin import crossing
from .sweep import boxes, sparse


class SinglePass(unittest.TestCase):
    def test_split_manifest(self):
        report = json.loads((OUT / "splits.json").read_text())
        report["reserve"] = json.loads((OUT / "reserve.json").read_text())
        seen = set()
        for part, n in [("fit", 4096), ("dev", 1024), ("val", 3226), ("reserve", 2048)]:
            keys = names(part)
            self.assertEqual(n, len(keys))
            self.assertEqual(n, len(set(keys) - seen))
            seen.update(keys)
            self.assertEqual(
                hashlib.sha256("\n".join(keys).encode()).hexdigest(), report[part]["sha256"]
            )

    def test_identity(self):
        for key in ("scrfd10", "scrfd34"):
            src = load_graph(key)
            ref = fold(key, np.stack([identity()] * 3))
            self.assertEqual(verify_graph(src, ref), [])

    def test_tying_and_rejection(self):
        maps = np.stack([identity()] * 3)
        maps[1, 3, 2] = 0.1
        with self.assertRaisesRegex(ValueError, "untie"):
            fold("scrfd34", maps)
        maps[1, 3, 2] = np.nan
        with self.assertRaisesRegex(ValueError, "Invalid"):
            fold("scrfd10", maps)
        with self.assertRaises(ValueError):
            fold("scrfd10", maps[:1])

    def test_detect_changed_graph(self):
        src = load_graph("scrfd10")
        altered = load_graph("scrfd10")
        altered.graph.node[0].name = "changed"
        with self.assertRaises(ValueError):
            verify_graph(src, altered)
        altered = load_graph("scrfd10")
        altered.graph.initializer[0].name = "wrong"
        with self.assertRaises(ValueError):
            verify_graph(src, altered)

    def test_fixed_budget(self):
        for key, cost, groups in [("scrfd34", 45262745600, 1), ("scrfd10", 13340684800, 3)]:
            model = load_graph(key)
            self.assertEqual(len(set(layout(model)[0])), groups)
            self.assertEqual(budget(model)["conv_mac"], cost)
            with np.load(LOCAL / f"{key}_center_maps.npz") as f:
                updated = fold(key, f["selected"])
            self.assertEqual(updated.SerializeToString(), artifact(key, "center").read_bytes())
            changes = verify_graph(model, updated)
            self.assertTrue(changes and all("stride_reg" in name for name in changes))

    def test_center_conserves_sizes_and_scores(self):
        rng = np.random.default_rng(100)
        raw = rng.random((len(CELLS), 30), dtype=np.float32)
        for key in ("scrfd34", "scrfd10"):
            with np.load(LOCAL / f"{key}_center_maps.npz") as f:
                _, scales = layout(load_graph(key))
                result = explicit(raw, CELLS, scales, f["selected"])
                np.testing.assert_allclose(result[:, :2], raw[:, :2], atol=1e-6)
                np.testing.assert_array_equal(result[:, 10:], raw[:, 10:])

                def sizes(v):
                    return v[:, 2:10].reshape(-1, 2, 2).sum(1)

                np.testing.assert_allclose(sizes(result), sizes(raw), atol=1e-6)

    def test_horizontal_flip(self):
        arr = np.arange(2 * 42).reshape(2, 42).astype("f")
        np.testing.assert_array_equal(mirror(mirror(arr)), arr)
        self.assertEqual(mirror(arr)[0, 10], -arr[0, 12])
        np.testing.assert_array_equal(mirror(arr)[:, 31:35], arr[:, [33, 32, 31, 34]])

    def test_soft_hit_gradient(self):
        target = np.array([[2.0, 2.0, 2.0, 2.0]])
        base = np.array([[1.6, 1.1, 2.1, 1.5]])

        def cost(x):
            return crossing(x[None], base, target, np.array([[0.2]]))

        diff = check_grad(
            lambda x: cost(x)[0].item(),
            lambda x: cost(x)[1].ravel(),
            np.array([0.02, 0.12, -0.04, 0.15]),
        )
        self.assertLess(diff, 1e-5)

    def test_sparse_crossing_prefilter(self):
        # A below-threshold anchor must not be lost if the learned logit raises it.
        raw = np.zeros((len(CELLS), 30), "f")
        raw[:, :2] = 0.01
        raw[8, 1] = 0.048
        raw[:, 2:10] = 1
        op = np.zeros((3, 31, 10), "f")
        op[:, 30, 1] = 0.5
        sample = sparse(raw, np.ones(3), op)
        self.assertEqual(len(boxes(sample, (1, 0, 0), 0, 0)), 0)
        self.assertEqual(len(boxes(sample, (1, 0, 0), 1, 0)), 1)

    def test_deployed_accuracy(self):
        for key in ("scrfd34", "scrfd10"):
            with np.load(LOCAL / f"{key}_center_maps.npz") as f:
                err = numerical(key, "center", f["selected"], False, 1)
            self.assertEqual(err["landmarks"]["max"], 0)
            self.assertEqual(err["score"]["max"], 0)
            self.assertLess(err["distance_stride_units"]["max"], 0.0001)

    def test_against_production(self):
        model = Detector("scrfd10", accelerate=False)
        with ZipFile(VAL) as z:
            img = decode(z.read("WIDER_val/images/" + names("val")[1]))
        x, params = tensor(img)
        raw = flatten(model.net.run(x))
        rows = replay(raw, CELLS, params)
        self.assertGreater(len(rows), 1)
        np.testing.assert_allclose(rows, model(img)[:, [0, 1, 2, 3, -1]], atol=1e-4)
        with patch("app.Pipeline", side_effect=AssertionError("Unnecessary pipeline")):
            pipe = DetectionOnly("scrfd10", "center", 0.5, False)
            with patch.object(pipe.det.net, "run", wraps=pipe.det.net.run) as run:
                results = pipe.analyze(img)
                self.assertEqual(run.call_count, 1)
            self.assertGreater(len(results), 1)
            self.assertEqual(set(results[0]), {"box_xyxy", "detection"})
            self.assertEqual(draw(img, results).shape, img.shape)
        with self.assertRaises(ValueError):
            DetectionOnly("scrfd10", "center", 0.01, False)

    def test_stream_without_camera(self):
        from app import live

        with ZipFile(VAL) as z:
            img = decode(z.read("WIDER_val/images/" + names("val")[1]))
        pipe = DetectionOnly("scrfd10", "center", 0.5, False)
        with (
            patch("app.cv2.VideoCapture") as camera,
            patch("app.cv2.waitKey", side_effect=[-1, 27]),
            patch("app.cv2.getWindowProperty", return_value=1),
            patch("app.cv2.destroyAllWindows") as close,
            patch("app.cv2.imshow") as display,
            patch.object(pipe.det.net, "run", wraps=pipe.det.net.run) as run,
        ):
            device = camera.return_value
            device.read.side_effect = [(True, img), (True, np.zeros_like(img))]
            live(pipe, 0)
            camera.assert_called_once_with(0)
            self.assertEqual(display.call_count, 2)
            self.assertEqual(run.call_count, 2)
            device.release.assert_called_once()
            close.assert_called_once()

    def test_six_output_transfer(self):
        from .plain import inverse

        ops = np.stack([identity()] * 3)
        ops[:, 0, 2] += 0.02
        ops[:, 2, 4] -= 0.04
        ops[:, 30, 5] += 0.01
        raw = np.random.default_rng(42).random((len(CELLS), 30), dtype=np.float32)
        _, scales = layout(load_graph("scrfd34plain"))
        recovered = explicit(explicit(raw, CELLS, scales, ops), CELLS, scales, inverse(ops))
        np.testing.assert_allclose(recovered, raw, atol=1e-6)
        m = fold("scrfd34plain", ops)
        self.assertEqual(len(m.graph.output), 6)
        self.assertEqual(budget(m)["conv_mac"], 44875673600)
        ops[:, 12, 7] = 0.05
        with self.assertRaisesRegex(ValueError, "missing branch"):
            fold("scrfd34plain", ops)
        with self.assertRaises(ValueError):
            DetectionOnly("scrfd34plain", "margin", 0.5, False)

    def test_plain_baseline(self):
        model = Detector("scrfd34plain", accelerate=False)
        with np.load(LOCAL / "scrfd34plain_center_maps.npz") as f:
            op = f["selected"]
        folded = fold("scrfd34plain", op)
        self.assertEqual(folded.SerializeToString(), artifact("scrfd34plain", "center").read_bytes())
        self.assertTrue(
            all("stride_reg" in key for key in verify_graph(load_graph("scrfd34plain"), folded))
        )
        err = numerical("scrfd34plain", "center", op, False, 1)
        self.assertEqual(err["score"]["max"], 0)
        self.assertLess(err["distance_stride_units"]["max"], 1e-4)
        with ZipFile(VAL) as z:
            img = decode(z.read("WIDER_val/images/" + names("val")[1]))
        rows = model(img)
        self.assertGreater(len(rows), 1)
        self.assertTrue(np.all(rows[:, 4:14] == 0))
