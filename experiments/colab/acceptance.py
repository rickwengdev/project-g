"""Independent algebra and matched-checkpoint checks, with no billable runtime."""

import unittest
from unittest.mock import patch
from zipfile import ZipFile

import onnx

from app import DetectionOnly, main
from dataset import decode
from experiments.single.dataset import VAL, names

from .ablation import selected_spec
from .analysis_report import decompose
from .audit import KEY, ROOT, SOURCE, structural
from .controls import FIELDS, read
from .guard import interpolate
from .panels import digest
from .recovery import check


class ControlAcceptance(unittest.TestCase):
    def test_same_recipe(self):
        ref = read("training")
        self.assertEqual(selected_spec(), [1, 2, 1])
        for arm in ("fixed", "nodistill"):
            result = read(arm + "_training")
            self.assertEqual([result[k] for k in FIELDS], [ref[k] for k in FIELDS])
            self.assertEqual(result["nonlinear_distillation"], arm == "fixed")
            self.assertEqual(result["dilation"], [1, 1, 1])
            self.assertEqual(digest(ROOT / f"{arm}.onnx"), result["onnx_sha256"])
            self.assertEqual(sum(r["cosine"] < 0 for r in result["history"]), result["conflicts"])
        self.assertNotEqual(
            read("fixed_training")["onnx_sha256"], read("nodistill_training")["onnx_sha256"]
        )

    def test_graph_and_budget(self):
        for arm, dilation in [
            ("fixed", [1, 1, 1]),
            ("nodistill", [1, 1, 1]),
            ("guard", [1, 1, 1]),
            ("gpu", [1, 2, 1]),
        ]:
            info = structural(ROOT / f"{arm}.onnx", dilation)
            self.assertEqual(info["budget"], read("graph")["budget"])
        self.assertEqual(read("guard")["decision"], "motion")
        self.assertFalse(read("guard")["confirmed"])
        self.assertEqual(interpolate(read("guard")["spec"]), onnx.load(ROOT / "guard.onnx"))
        score = "bbox_head.stride_cls."
        base = [t for t in onnx.load(SOURCE).graph.initializer if t.name.startswith(score)]
        final = [t for t in onnx.load(ROOT / "guard.onnx").graph.initializer if t.name.startswith(score)]
        self.assertEqual(base, final)
        check()

    def test_cli_controls_are_single_pass(self):
        with ZipFile(VAL) as z:
            im = decode(z.read("WIDER_val/images/" + names("val")[1]))
        for arm in ("fixed", "nodistill", "guard"):
            pipe = DetectionOnly(KEY, arm, 0.5, False)
            with patch.object(pipe.det.net, "run", wraps=pipe.det.net.run) as run:
                hits = pipe.analyze(im)
                self.assertEqual(run.call_count, 1)
                self.assertGreater(len(hits), 1)
                self.assertTrue(all(set(x) == {"box_xyxy", "detection"} for x in hits))
            with self.assertRaises(ValueError):
                DetectionOnly("scrfd10", arm, 0.5, False)
        # Unknown names are rejected by the public parser, before any weight path is touched.
        with (
            patch("sys.argv", ["face", "detect", "file.jpg", "--variant", "unknown"]),
            patch("sys.stderr"),
            self.assertRaises(SystemExit) as error,
        ):
            main()
        self.assertEqual(error.exception.code, 2)

    def test_counterfactuals(self):
        for family in ["initial", "trained"]:
            m = read(family + "_mechanism")
            self.assertLess(max(m["endpoint_max_error_pp"].values()), 0.01)
            eff = m["effects"]
            for k in ("easy", "medium", "hard"):
                self.assertAlmostEqual(
                    eff["total"][k]["pp"], eff["score"][k]["pp"] + eff["box"][k]["pp"]
                )

    def test_ordered_differences(self):
        def row(x):
            return {"hard": {"selected_minus_pp": x, "ci95_pp": [x - 0.01, x + 0.01]}}

        cols = {
            "wider": {
                "fixed−joint": row(0.6),
                "nodistill−fixed": row(-0.2),
                "nodistill−motion": row(-0.5),
            }
        }
        with patch(
            "experiments.colab.analysis_report.read", return_value={"results": {"motion": row(-0.9)}}
        ):
            measurements = decompose(cols)["wider"]["hard"]
        self.assertAlmostEqual(measurements["field"]["pp"], -0.6)
        self.assertAlmostEqual(measurements["distillation"]["pp"], 0.2)
        self.assertLess(measurements["field"]["ci95"][0], measurements["field"]["ci95"][1])

    def test_recovery_lock(self):
        record = read("intervention_freeze")
        self.assertEqual(record["counts"], {"oi": 512, "ufdd": 512})
        self.assertLess(read("guard")["confirmation"]["value"], 0)
        self.assertEqual(len(read("guard")["screen"]), 27)
