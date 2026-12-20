"""Independent checks of the estimand, geometry, folds, CLI and leakage barriers."""

import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import onnx
from onnx import numpy_helper as nh
from scipy.special import expit, logit

from app import DetectionOnly
from experiments.direction.verify_results import direct
from experiments.robust.data import old_split

from .build import verify
from .common import OUT, PLAN, ROOT, ZERO, examples
from .convert import compile_bytes
from .diagnose import ideal
from .evaluate import measure, summarize
from .exponential import replay
from .novel import rectangle
from .panels import BUDGET, COLAB, PRIOR
from .registry import ADAPTERS, FILES, family, fewshot, path, trained, variants


class TestTransfer(unittest.TestCase):
    def test_one_shared_rule(self):
        state = verify()
        self.assertEqual(len(state["models"]), 21)
        self.assertEqual({family(k) for k in FILES}, set(PLAN["families"]))
        self.assertEqual(sum(family(k) != "YOLOv5" for k in FILES), 17)
        self.assertEqual(sum(not e["over_24g"] for e in state["models"].values()), 14)
        for k, v in state["models"].items():
            self.assertEqual(ADAPTERS[k].__name__.split(".")[-1], v["adapter"])
            for tag in ["conv_mac", "matmul_mac", "nodes", "conv", "matmul"]:
                self.assertEqual(v["before"][tag], v["after"][tag])
            self.assertEqual(v["dev"]["count_mismatch_images"], 0)
            self.assertLess(v["dev"]["max_abs_xywh"], 0.001)
            self.assertLess(v["dev"]["max_abs_score"], 0.00001)
        self.assertEqual(
            len({e["before"]["sha256"] for e in state["models"].values()}), 21
        )
        self.assertEqual(
            json.loads((OUT / "portable.json").read_text())["matches"],
            {k: e["after"]["sha256"] for k, e in state["models"].items()},
        )

    def test_exact_factorial(self):
        t = variants(ZERO)
        self.assertEqual(list(t), PLAN["arms"])
        for k, expected in [
            ("geometry", ["shift", "size"]),
            ("size_rank", ["size", "rank"]),
            ("shift_rank", ["shift", "rank"]),
            ("zero", ["geometry", "rank"]),
        ]:
            np.testing.assert_array_equal(t[k], sum(t[v] for v in expected))
        before = t["zero"].copy()
        rows = np.zeros((10, 9))
        rows[:, 2] = 0.75
        rows[:, 5:] = [0.4, 0.2, 0.8, 1.1]
        after = fewshot(rows, t["zero"])
        self.assertFalse(np.array_equal(before, after))
        np.testing.assert_array_equal(before, t["zero"])
        np.testing.assert_array_equal(before[:, 4], after[:, 4])
        for value in t.values():
            self.assertTrue(
                (
                    np.abs(value) <= np.array([0.035, 0.035, 0.08, 0.08, 0.1]) + 1.0e-7
                ).all()
            )
            self.assertLessEqual(value[:, 4].max(), 0.0)

    def test_pivot(self):
        x = np.linspace(-20, 18, 10001)
        for p in (0.05, 0.05**2):
            for slope in [-0.1, -0.03, 0]:
                out = expit(x + slope * (x - logit(p)))
                np.testing.assert_array_equal(out > p, expit(x) > p)
                self.assertTrue(np.all(out[expit(x) > p] <= expit(x)[expit(x) > p]))

    def test_exponential_anchor_tangent(self):
        t = trained()["zero"]
        a = np.array([[0, 5, 6, 8, 12, 0, 0, 0, 0, 0.78, 1]], "f")
        np.testing.assert_allclose(
            replay("retina50", a, t)[:, :4],
            ideal(replay("retina50", a, ZERO), t)[:, :4],
            atol=1.0e-5,
        )
        a[0, 7:9] = np.log(2)
        np.testing.assert_allclose(
            replay("yunet", a, t)[:, :4],
            ideal(replay("yunet", a, ZERO), t)[:, :4],
            atol=1.0e-5,
        )
        self.assertEqual(replay("yunet", np.empty((0, 11), "f"), t).shape, (0, 6))

    def test_match_geometry(self):
        p = np.array([[12.0, 10.0, 4.0, 6.0, 0.8, 2.0]])
        row = examples(p, np.array([[13.0, 10.0, 4.0, 6.0]]), np.ones(1, bool))
        np.testing.assert_allclose(
            row[0], [2, 0.8, 2 / 3, 0.25, 1 / 6, 0.25, 0, 1, 1], rtol=1.0e-6
        )

    def test_ap_and_masks(self):
        p = {
            "a": np.array(
                [[0, 0, 9, 9, 0.9], [1, 1, 9, 9, 0.8], [20, 20, 8, 8, 0.7]], "f"
            ),
            "b": np.array([[0, 0, 7, 7, 0.95]], "f"),
        }
        gt = {
            "a": (np.array([[0, 0, 9, 9], [20, 20, 8, 8]]), np.array([True, False])),
            "b": (np.empty((0, 4)), np.empty(0, bool)),
        }
        self.assertAlmostEqual(measure(p, gt)[0], 0.5)
        self.assertAlmostEqual(measure(p, gt)[0], direct(p, gt)["ap50"])
        p["a"][0, 0] = 2
        self.assertLess(measure(p, gt, cut=0.75)[0], measure(p, gt)[0])

    def test_held_out_architecture_unit(self):
        # Within-family duplication should not change the weight of the family.
        x = {"yolo5m": 100.0, "scrfd10": -0.5, "scrfd34": -0.5, "y7": 1.0}
        items = {
            k: {arm: {"delta_pp": v} for arm in PLAN["arms"]} for k, v in x.items()
        }
        arrays = {
            k: {
                "base": np.zeros(101),
                "zero": np.full(101, v / 100),
                "geometry": np.zeros(101),
                "few16": np.zeros(101),
            }
            for k, v in x.items()
        }
        obj = summarize("test", items, arrays)
        self.assertEqual(set(obj["unseen"]), {"SCRFD", "YOLOv7"})
        self.assertAlmostEqual(obj["macro"]["zero"]["pp"], 0.25)

    def test_prior_overlap(self):
        old = set()
        for root, p in [
            (PRIOR, "oi"),
            (PRIOR, "extra"),
            (COLAB, "oi"),
            (COLAB, "audit_oi"),
            (BUDGET, "audit_oi"),
        ]:
            old.update(json.loads((root / (p + ".json")).read_text()).values())
        oi = json.loads((ROOT / "audit_oi.json").read_text())
        self.assertEqual(len(old), 4016)
        self.assertEqual(len(set(oi.values()) - old), 512)
        past = set()
        for root, p in [
            (PRIOR, "new"),
            (COLAB, "ufdd"),
            (COLAB, "audit_ufdd"),
            (BUDGET, "audit_ufdd"),
        ]:
            past.update(json.loads((root / (p + ".json")).read_text()).values())
        for part in ["fit", "dev"]:
            past.update(old_split(part)[0].values())
        self.assertEqual(len(past), 4468)
        self.assertEqual(
            len(
                set(json.loads((ROOT / "audit_ufdd.json").read_text()).values()) - past
            ),
            512,
        )
        m = json.loads((OUT / "novel/panel.json").read_text())
        self.assertEqual(m["overlap_prior_full_fddb"], 0)
        self.assertEqual((m["images"], m["boxes"]), (256, 457))

    def test_ellipse(self):
        np.testing.assert_allclose(
            rectangle([20, 10, np.pi / 2, 30, 30, 1]), [20, 10, 20, 40]
        )

    def test_converter_guards(self):
        with self.assertRaises(ValueError):
            compile_bytes(path("yunet"))
        with tempfile.TemporaryDirectory() as tmp:
            src = Path(tmp) / "edited.onnx"
            m = onnx.load(FILES["yunet"])
            w = m.graph.initializer[0]
            x = nh.to_array(w).copy()
            x.ravel()[0] += 0.0002
            w.CopyFrom(nh.from_array(x, w.name))
            onnx.save(m, src)
            data, meta = compile_bytes(src)
            self.assertFalse(meta["measured_checkpoint"])
            src.write_bytes(data)
            with self.assertRaises(ValueError):
                compile_bytes(src)
            m.graph.node[0].name = "mismatch"
            onnx.save(m, src)
            with self.assertRaises(ValueError):
                compile_bytes(src)

    def test_cli(self):
        with patch("experiments.l4.deploy.detector") as mock:
            for key in FILES:
                for variant, arm in [
                    ("l4", "zero"),
                    ("l4-base", "base"),
                    ("l4-16", "few16"),
                ]:
                    net = DetectionOnly(key, variant, 0.5, False)
                    mock.assert_called_with(key, arm, False)
                    net.det.return_value = np.array(
                        [[0, 0, 8, 5, 0.7], [6, 4, 2, 2, 0.2], [20, 4, 4, 4, 0.8]]
                    )
                    self.assertEqual(
                        len(net.analyze(np.zeros((32, 32, 3), "uint8"))), 2
                    )


if __name__ == "__main__":
    unittest.main()
