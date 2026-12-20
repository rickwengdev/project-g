"""Check the two inference contracts, independent folds and decision rules."""

import hashlib
import json
import tempfile
import unittest
from copy import deepcopy
from pathlib import Path
from unittest.mock import patch
from zipfile import ZipFile

import numpy as np
import onnx
from onnx import numpy_helper as nh

from app import DetectionOnly
from experiments.l4.convert import load, signature
from experiments.l4.registry import family

from .build import verify
from .core import (
    BASE,
    DIRECT,
    EXTRA,
    FAMILIES,
    FILES,
    ORIGINAL,
    OUT,
    PLAN,
    fold,
    target,
)
from .evaluate import average, components, decision, stats
from .panels import SPLITS
from .rules import mix
from .standalone import compile_bytes


def read(name):
    return json.loads((OUT / f"{name}.json").read_text())


class Contracts(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.state = verify()
        cls.entries = cls.state["models"]

    def test_roles(self):
        self.assertEqual(len(ORIGINAL), 20)
        self.assertEqual(len(self.entries), 22)
        self.assertEqual(set(ORIGINAL), set(read("training")["experts"]))
        self.assertEqual(set(ORIGINAL), set(read("bank")))
        self.assertEqual(set(FILES) - set(ORIGINAL), {EXTRA, "y5p"})
        self.assertEqual(len(FAMILIES), 8)
        self.assertEqual(len(read("training")["seeds"]), 5)
        self.assertEqual(len(PLAN["controls"]), 18)
        self.assertEqual(
            len({v["before"]["sha256"] for v in self.entries.values()}), 22
        )
        self.assertEqual(
            sum(
                v["before"]["conv_mac"] <= 24_000_000_000 for v in self.entries.values()
            ),
            14,
        )

    def test_target_erasure(self):
        data = read("bank")
        for k, entry in self.entries.items():
            g = family(k)
            expected = fold(g, data)
            allowed = {j: v for j, v in data.items() if family(j) != g}
            # Remove every source record belonging to the target family.
            self.assertEqual(expected, fold(g, allowed))
            self.assertEqual(entry["sources"], sorted(allowed))
            x = np.asarray(entry["analysis"]["descriptor"])
            recovered = mix(x, fold(g, allowed))[0]
            np.testing.assert_array_equal(recovered, entry["parameters"]["adapt"])

    def test_no_label_dependency(self):
        import experiments.adapt.standalone as tool

        source = FILES["yunet"]
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp)
            (p / "layouts.json").write_bytes((OUT / "layouts.json").read_bytes())
            with patch.object(tool, "DATA", p):
                _, receipt = compile_bytes(source, "pure")
                self.assertEqual(receipt["source_experts"], 0)
                with self.assertRaises(FileNotFoundError):
                    compile_bytes(source, "adapt")

    def test_equivalent_outputs(self):
        for record in self.entries.values():
            for method in DIRECT:
                trial = record[method]
                for field in ["conv_mac", "matmul_mac", "nodes", "conv", "matmul"]:
                    self.assertEqual(trial["cost"][field], record["before"][field])
                self.assertEqual(trial["different_counts"], 0)
                self.assertLess(trial["max_box_error"], 0.002)
                self.assertLess(trial["max_score_error"], 0.00001)
                self.assertGreater(trial["checked"], 0)

    def test_signed_gates_and_components(self):
        for e in self.entries.values():
            par = {k: np.array(v) for k, v in e["parameters"].items()}
            self.assertEqual(set(par), set(PLAN["controls"]))
            for t in par.values():
                self.assertTrue(np.isfinite(t).all())
                self.assertTrue((t[:, 4] <= 0).all())
                self.assertTrue(
                    (
                        np.abs(t) <= [0.035001, 0.035001, 0.08001, 0.08001, 0.100001]
                    ).all()
                )
            np.testing.assert_array_equal(
                par["pure"], par["pure_center"] + par["pure_rank"]
            )
            np.testing.assert_array_equal(
                par["adapt"], par["center"] + par["scale"] + par["rank"]
            )
            np.testing.assert_allclose(
                par["no_guard"][:, 2:4] * np.array(e["analysis"]["gate"]),
                par["adapt"][:, 2:4],
            )
            np.testing.assert_allclose(np.sum(e["analysis"]["weights"], axis=0), 1.0)
            np.testing.assert_array_equal(par["adapt"], par["legacy_projection"])

    def test_intervention_needs_weights(self):
        original = load(FILES["yunet"])
        v = original.graph.initializer
        name = original.graph.node[59].input[2]
        b = next(t for t in v if t.name == name)
        x = nh.to_array(b).copy()
        x[0] += 0.1
        b.CopyFrom(nh.from_array(x, b.name))
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / "different.onnx"
            onnx.save(original, p)
            self.assertEqual(signature(original), signature(load(FILES["yunet"])))
            # The original and +.1 YuNet horizontal biases are both outside
            # the upper clip limit of the held-out source standardization.
            # Preserve the observed plateau and test a second point inside it.
            base = self.entries["yunet"]["parameters"]
            np.testing.assert_array_equal(
                compile_bytes(p, "adapt")[1]["coefficients"], base["adapt"]
            )
            self.assertFalse(
                np.allclose(compile_bytes(p, "pure")[1]["coefficients"], base["pure"])
            )
            x[0] = 0
            b.CopyFrom(nh.from_array(x, b.name))
            onnx.save(original, p)
            for method in DIRECT:
                blob, rec = compile_bytes(p, method)
                self.assertFalse(rec["measured"])
                old = self.entries["yunet"]["parameters"][method]
                self.assertFalse(
                    np.allclose(old, rec["coefficients"], atol=1.0e-10, rtol=1.0e-10)
                )
                new = p.parent / f"{method}.onnx"
                new.write_bytes(blob)
                with self.assertRaises(ValueError):
                    compile_bytes(new, method)
        with self.assertRaises(ValueError):
            compile_bytes(target("yunet", "adapt"), "pure")

    def test_archive(self):
        file = BASE / "output/adapt/weight-transfer.zip"
        info = read("portable")
        self.assertEqual(info["sha256"], hashlib.sha256(file.read_bytes()).hexdigest())
        self.assertTrue(info["pure_without_bank"])
        with ZipFile(file) as z:
            self.assertTrue(
                all(f.endswith((".md", ".py", ".txt", ".json")) for f in z.namelist())
            )
            self.assertEqual(
                z.read("convert.py"),
                (Path(__file__).parent / "standalone.py").read_bytes(),
            )
        for method in DIRECT:
            self.assertEqual(
                info["verified"][method],
                {k: e[method]["cost"]["sha256"] for k, e in self.entries.items()},
            )

    def test_cli(self):
        with patch("experiments.adapt.deploy.detector") as mock:
            for k in FILES:
                for variant, arm in [
                    ("weight-only", "pure"),
                    ("weight-base", "base"),
                    ("weight-transfer", "adapt"),
                ]:
                    net = DetectionOnly(k, variant, 0.5, False)
                    mock.assert_called_with(k, arm, False)
                    net.det.return_value = np.array(
                        [[0, 0, 5, 4, 0.8], [2, 4, 5, 7, 0.2], [5, 5, 7, 7, 0.85]]
                    )
                    self.assertEqual(
                        len(net.analyze(np.zeros((32, 32, 3), "uint8"))), 2
                    )
        with self.assertRaises(ValueError):
            DetectionOnly(EXTRA, "budget", 0.5, False)


class Statistics(unittest.TestCase):
    def test_average_exclusions(self):
        vals = {k: float(family(k) == "SCRFD") for k in ORIGINAL}
        vals[EXTRA] = vals["y5p"] = 1000.0
        self.assertAlmostEqual(average(vals), 1 / 8)

    def test_attribution_is_separate(self):
        single = {
            "vs_base": {"lower8_pp": 0.04},
            "ap75_pp": 0,
            "vs_equal": {"lower8_pp": 0.01},
            "vs_shuffle": {"lower8_pp": 0.02},
        }
        seed = {
            "macro": {m: deepcopy(single) for m in DIRECT},
            "positive_families": {m: FAMILIES for m in DIRECT},
        }
        panels = {s: deepcopy(seed) for s in SPLITS}
        self.assertTrue(decision(panels)["adapt"]["passes"])
        panels["ufdd"]["macro"]["adapt"]["vs_equal"]["lower8_pp"] = 0.0
        self.assertFalse(decision(panels)["weight_specific"])
        panels["fddb"]["macro"]["adapt"]["ap75_pp"] = -1.01
        panels["oi"]["positive_families"]["pure"] = FAMILIES[:4]
        for m in DIRECT:
            self.assertFalse(decision(panels)[m]["passes"])

    def test_adjustment_and_allocation(self):
        t = stats(np.r_[0.5, np.linspace(-0.01, 1, 4000)])
        self.assertLess(t["lower8_pp"], 0)
        self.assertGreater(t["ci95_pp"][0], 0)
        v = {
            "base": 0,
            "adapt": 1,
            "center": 0,
            "rank": 0,
            "scale": 0,
            "center_rank": 0,
            "center_scale": 0,
            "scale_rank": 0,
        }
        np.testing.assert_allclose(list(components(v).values()), [1 / 3] * 3)


if __name__ == "__main__":
    unittest.main()
