"""Regression tests on the deployment graph, split integrity and statistical gate."""

import json
import unittest
from unittest.mock import patch

import numpy as np
import onnx
from onnx.numpy_helper import to_array

from app import DetectionOnly
from experiments.colab.panels import PRIOR
from experiments.colab.panels import ROOT as COLAB
from experiments.robust.data import digest, old_split

from .mechanism import common, observed
from .run import ARMS, LOCK, MODELS, PLAN, ROOT, detector
from .study import decision, delta, inspect


class Gate(unittest.TestCase):
    def test_no_replacement_on_failure(self):
        self.assertEqual(len(ARMS), 4)
        bounds = {k: {"overall": {"lower16_pp": 0.1}} for k in ("yolo5m", "yolo11m")}
        panels = {
            s: {"comparisons": {k: json.loads(json.dumps(bounds)) for k in ARMS}}
            for s in ("ufdd", "oi")
        }
        panels["wider"] = {
            "results": {k: {"ap": PLAN["public"]["targets"].copy()} for k in ARMS}
        }
        lock = {"cost": {k: {"conv_mac": 24000000000} for k in ARMS}}
        self.assertTrue(all(a["passes"] for a in decision(lock, panels).values()))
        lock["cost"]["other"]["conv_mac"] += 1
        panels["oi"]["comparisons"]["compact"]["yolo5m"]["overall"]["lower16_pp"] = 0
        panels["ufdd"]["comparisons"]["light"]["yolo11m"]["overall"]["lower16_pp"] = -1
        panels["wider"]["results"]["yolo"]["ap"]["medium"] -= 1.0e-5
        self.assertFalse(any(a["passes"] for a in decision(lock, panels).values()))

    def test_adjusted_bound(self):
        trial = np.r_[0.9, np.linspace(-0.01, 0.99, 4000)]
        res = delta(trial, np.zeros_like(trial))
        self.assertAlmostEqual(res["pp"], 90)
        self.assertTrue(res["lower16_pp"] < 0 < res["ci95_pp"][0])

    def test_ties_and_empty_images(self):
        box = [0, 0, 5, 5]
        item = np.array([box + [0.6]])
        gt = {
            "a": (np.array([box]), np.ones(1, bool)),
            "b": (np.empty((0, 4)), np.empty(0, bool)),
        }
        rows = observed({"a": item, "b": item}, gt, False)["overall"]
        self.assertEqual(rows["ap_all_scores"], 0.5)
        self.assertEqual(rows["max_recall"], 1)
        a, b = common({"k": np.vstack([item, item])}, {"k": item})
        self.assertEqual(len(a["k"]), len(b["k"]))
        self.assertEqual(len(a["k"]), 1)

    def test_route_and_bad_pairs(self):
        with self.assertRaises(ValueError):
            DetectionOnly("scrfd34", "budget", 0.5, False)
        with self.assertRaises(ValueError):
            DetectionOnly("yolo5m", "center", 0.5, False)
        with self.assertRaises(ValueError):
            DetectionOnly("yolo11s", "budget", 0.01, False)
        with patch("experiments.budget.run.detector") as mock:
            for name, arm in zip(
                ("yolo5m", "scrfd10", "yolo11s", "scrfd34plain"), ARMS, strict=True
            ):
                p = DetectionOnly(name, "budget", 0.5, False)
                mock.assert_called_with(arm, False)
                blank = np.zeros((60, 60, 3), "uint8")
                p.det.return_value = np.array(
                    [[0, 0, 8, 8, 0.6], [9, 9, 5, 5, 0.3], [40, 40, 25, 25, 0.7]]
                )
                self.assertEqual(
                    [v["box_xyxy"] for v in p.analyze(blank)],
                    [[0, 0, 8, 8], [40, 40, 60, 60]],
                )

    def test_ids(self):
        paths = [
            PRIOR / "oi.json",
            PRIOR / "extra.json",
            COLAB / "oi.json",
            COLAB / "audit_oi.json",
            ROOT / "audit_oi.json",
        ]
        ids = set()
        hashes = set()
        for p in paths:
            subset = json.loads(p.read_text())
            self.assertFalse(ids.intersection(subset))
            self.assertFalse(hashes.intersection(subset.values()))
            ids.update(subset)
            hashes.update(subset.values())
        self.assertEqual(len(hashes), 4016)
        uf = set(json.loads((ROOT / "audit_ufdd.json").read_text()).values())
        self.assertEqual(len(uf), 512)
        for p in [PRIOR / "new.json", COLAB / "ufdd.json", COLAB / "audit_ufdd.json"]:
            self.assertFalse(uf.intersection(json.loads(p.read_text()).values()))
        for k in ["fit", "dev"]:
            self.assertFalse(uf.intersection(old_split(k)[0].values()))

    def test_frozen_cost_and_provenance(self):
        seal = json.loads(LOCK.read_text())
        for k in ARMS:
            path = MODELS[k]
            self.assertEqual(inspect(path), seal["cost"][k])
            self.assertLessEqual(seal["cost"][k]["total_mac"], PLAN["max_conv_mac"])
        with (
            patch("experiments.budget.run.digest", return_value="tamper"),
            self.assertRaises(ValueError),
        ):
            detector("light", False)

    def test_factorial_isolation(self):
        def weights(key):
            return {
                v.name: to_array(v).copy()
                for v in onnx.load(MODELS[key]).graph.initializer
                if v.name.startswith("model.23.m.")
            }

        base, g, t, full = [
            weights(k) for k in ["pruned", "geometry", "temperature", "yolo"]
        ]
        self.assertEqual(len(base), 6)
        for k, b in base.items():
            geo = np.arange(18) % 6 < 4
            np.testing.assert_array_equal(g[k][geo], full[k][geo])
            np.testing.assert_array_equal(t[k][~geo], full[k][~geo])
            np.testing.assert_array_equal(g[k][~geo], b[~geo])
            np.testing.assert_array_equal(t[k][geo], b[geo])

    def test_pinned_colab_receipt(self):
        receipt = json.loads((LOCK.parent / "compact.json").read_text())
        self.assertEqual(receipt["onnx_sha256"], digest(MODELS["compact"]))
        self.assertEqual(receipt["source"], digest(MODELS["motion"]))
        self.assertEqual(receipt["steps"], 512)
        self.assertTrue(np.all(np.array(receipt["after"]) < receipt["before"]))
        before = onnx.load(MODELS["motion"]).graph
        after = onnx.load(MODELS["compact"]).graph
        self.assertEqual(before.node, after.node)
        self.assertEqual(before.output, after.output)
        self.assertEqual(len(receipt["widths"]), 43)


if __name__ == "__main__":
    unittest.main()
