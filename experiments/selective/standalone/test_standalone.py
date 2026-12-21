"""Tests use synthetic mutations and ONNX only. No detection or benchmark inputs."""

import contextlib
import hashlib
import importlib
import io
import json
import shutil
import subprocess
import sys
import tempfile
import unittest
from copy import deepcopy
from pathlib import Path
from zipfile import ZipFile

import numpy as np
import onnx
from onnx import numpy_helper as nh

from .build import TOOL, WORK, weights

SUFFIX = ".face-cert.json"


class Portable(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.files = weights()
        WORK.mkdir(parents=True, exist_ok=True)
        sys.path.insert(0, str(TOOL))
        cls.addClassCleanup(sys.path.remove, str(TOOL))
        cls.tool = importlib.import_module("facecert.runtime")
        if not cls.tool.__file__.startswith(str(TOOL)):
            raise RuntimeError("Tests must exercise the packaged runtime")
        cls.raw = cls.files["yunet"].read_bytes()
        cls.output, cls.record = cls.tool.evaluate(cls.raw, "YuNet")

    def setUp(self):
        folder = tempfile.TemporaryDirectory(dir=WORK)
        self.addCleanup(folder.cleanup)
        self.root = Path(folder.name)
        self.source = self.root / "src.onnx"
        self.source.write_bytes(self.raw)
        self.receipt = self.root / "receipt.json"
        self.dest = self.root / "target.onnx"
        self.marker = Path(str(self.dest) + SUFFIX)

    def command(self, *args, ok=True):
        b, e = io.StringIO(), io.StringIO()
        with contextlib.redirect_stdout(b), contextlib.redirect_stderr(e):
            status = self.tool.main([str(q) for q in args])
        if not ok:
            self.assertEqual(status, 2)
            self.assertNotIn("Traceback", e.getvalue())
            return e.getvalue()
        self.assertEqual(status, 0, e.getvalue())
        return json.loads(b.getvalue())

    def test_archive_only_python(self):
        with ZipFile(TOOL) as z:
            self.assertIsNone(z.testzip())
            sources = {
                name: z.read(name).decode()
                for name in z.namelist()
                if name != "facecert/stamp.py"
            }
            code_stamp = hashlib.sha256(
                json.dumps(sources, sort_keys=True, separators=(",", ":")).encode()
            ).hexdigest()
            self.assertEqual(code_stamp, self.record["code_sha256"])
            manifest = json.loads((TOOL.parent / "bundle.json").read_text())
            self.assertEqual(code_stamp, manifest["code_sha256"])
            self.assertEqual(
                hashlib.sha256(TOOL.read_bytes()).hexdigest(), manifest["sha256"]
            )
            for name in z.namelist():
                self.assertTrue(name.endswith(".py"))
                source = z.read(name).decode()
                for text in (
                    "bank.json",
                    "onnxruntime",
                    "import cv2",
                    "from experiments.",
                    str(WORK),
                    "http://",
                    "https://",
                ):
                    self.assertNotIn(text, source)
            self.assertNotIn(
                str(self.record["input_sha256"]), z.read("facecert/catalog.py").decode()
            )

    def test_cli_end_to_end(self):
        shutil.copyfile(TOOL, self.root / "app.pyz")

        def launch(*argv):
            cmd = [sys.executable, "-I", "-B", "app.pyz", *argv]
            p = subprocess.run(
                cmd,
                cwd=self.root,
                text=True,
                capture_output=True,
                timeout=30,
                check=False,
            )
            self.assertEqual(p.returncode, 0, p.stderr)
            return json.loads(p.stdout)

        a = ["src.onnx", "--arch", "yunet"]
        issue = launch("issue", *a, "--receipt", "receipt.json")
        self.assertEqual(issue["status"], "issued")
        self.assertFalse(self.dest.exists())
        self.assertEqual(
            launch("verify", *a, "--receipt", "receipt.json")["status"], "verified"
        )
        launch("apply", *a, "--receipt", "receipt.json", "--out", "target.onnx")
        verify = launch("verify", *a, "--out", "target.onnx")
        self.assertEqual(issue["output_sha256"], verify["output_sha256"])
        self.assertEqual(self.receipt.read_bytes(), self.marker.read_bytes())
        self.assertEqual(self.dest.read_bytes(), self.output)
        self.assertEqual(self.source.read_bytes(), self.raw)

    def test_reserved_receipt_name(self):
        marker = Path(str(self.source) + SUFFIX)
        err = self.command(
            "issue", self.source, "--arch", "yunet", "--receipt", marker, ok=False
        )
        self.assertIn("保留", err)
        self.assertFalse(marker.exists())

    def test_preissued_marker(self):
        args = (self.source, "--arch", "yunet", "--receipt", self.marker)
        self.command("issue", *args)
        original = self.marker.read_bytes()
        self.command("apply", *args, "--out", self.dest)
        self.assertEqual(self.marker.read_bytes(), original)
        self.assertEqual(self.dest.read_bytes(), self.output)

    def test_refusal_exact_bytes(self):
        # A repeated legal protobuf field changes bytes but parsing the graph
        # merges both occurrences. A serialize/deserialize no-op would fail.
        baseline = self.files["scrfd05plain"].read_bytes()
        duplicate = onnx.ModelProto(producer_name="noncanonical").SerializeToString()
        raw = baseline + duplicate + duplicate
        self.assertNotEqual(onnx.load_model_from_string(raw).SerializeToString(), raw)
        result, p = self.tool.evaluate(raw, "scrfd")
        self.assertTrue(p["certificate"]["abstain"])
        self.assertEqual(result, raw)
        self.assertEqual(p["changed_tensors"], [])
        self.assertEqual(p["input_sha256"], p["output_sha256"])

    def test_rewrite_preserves_dag(self):
        p = self.record
        self.assertFalse(p["certificate"]["abstain"])
        self.assertNotEqual(self.raw, self.output)
        old = onnx.load_model_from_string(self.raw)
        new = onnx.load_model_from_string(self.output)
        self.assertEqual(old.graph.node, new.graph.node)
        self.assertEqual(old.metadata_props, new.metadata_props)
        self.assertEqual(
            [(t.name, list(t.dims)) for t in old.graph.initializer],
            [(t.name, list(t.dims)) for t in new.graph.initializer],
        )
        self.assertEqual(hashlib.sha256(self.output).hexdigest(), p["output_sha256"])

    def test_mismatched_arch_names(self):
        for tag in ("scrfd", "unknown", "clean", "slim1", "yolo11"):
            with self.subTest(tag=tag), self.assertRaisesRegex(ValueError, "架構"):
                self.tool.evaluate(self.raw, tag)
        # Two distinct sizes in the same family must not be interchangeable.
        with self.assertRaisesRegex(ValueError, "架構"):
            self.tool.evaluate(self.files["scrfd05"].read_bytes(), "scrfd10")

    def test_structural_constants(self):
        for key, prefix in [
            ("yolo8n", "model.22.dfl.conv.weight"),
            ("y5n", "model.21.face_select.0.weight"),
            ("yv2", "onnx::Mul_1589"),
        ]:
            with self.subTest(key=key):
                m = onnx.load(self.files[key], load_external_data=False)
                t = next(t for t in m.graph.initializer if t.name == prefix)
                x = nh.to_array(t).copy()
                x.ravel()[0] += 0.01
                t.CopyFrom(nh.from_array(x, t.name))
                with self.assertRaisesRegex(ValueError, "常數"):
                    self.tool.evaluate(m.SerializeToString(), key)

    def test_nonfinite_parameter(self):
        m = onnx.load_model_from_string(self.raw)
        name = next(n.input[1] for n in m.graph.node if n.op_type == "Conv")
        t = next(t for t in m.graph.initializer if t.name == name)
        a = nh.to_array(t).copy()
        a.ravel()[0] = np.nan
        t.CopyFrom(nh.from_array(a, t.name))
        with self.assertRaisesRegex(ValueError, "非有限"):
            self.tool.evaluate(m.SerializeToString(), "yunet")

    def test_reject_external_parameters_and_constants(self):
        for variant in ("initializer", "constant", "tensor_list"):
            m = onnx.load_model_from_string(self.raw)
            if variant == "initializer":
                t = m.graph.initializer[0]
            else:
                a = m.graph.node[0].attribute.add()
                t = a.t if variant == "constant" else a.tensors.add()
            t.data_location = onnx.TensorProto.EXTERNAL
            t.external_data.add(key="location", value="never-read.onnx")
            with (
                self.subTest(variant=variant),
                self.assertRaisesRegex(ValueError, "外部張量"),
            ):
                self.tool.evaluate(m.SerializeToString(), "yunet")

    def test_refuse_changed_source_even_with_same_layout(self):
        m = onnx.load_model_from_string(self.raw)
        m.producer_version = "changed"
        with self.assertRaisesRegex(ValueError, "綁定"):
            self.tool.evaluate(m.SerializeToString(), "yunet", self.record)

    def test_receipt_bound_to_program_version(self):
        claim = deepcopy(self.record)
        claim["code_sha256"] = "f" * 64
        with self.assertRaisesRegex(ValueError, "欄位"):
            self.tool.evaluate(self.raw, "yunet", claim)

    def test_refuse_other_converter_marker(self):
        m = onnx.load_model_from_string(self.raw)
        m.metadata_props.add(key="project_g_l4", value="converted")
        with self.assertRaisesRegex(ValueError, "校正標記"):
            self.tool.evaluate(m.SerializeToString(), "yunet")

    def test_tamper_proof_or_parent(self):
        for field in [
            "theta",
            "reason",
            "corner",
            "abstain",
            "sha",
            "extra",
            "nodes",
            "version",
        ]:
            p = deepcopy(self.record)
            inner = p["certificate"]
            e = next(v for g in inner["groups"] for v in g["axes"] if v["accepted"])
            if field == "theta":
                inner["theta"][0][0] += 0.0001
            if field == "reason":
                e["reason"] = "changed"
            if field == "corner":
                e["trials"][0]["levels"][0]["intervals"][0][1][0] += 1e-9
            if field == "abstain":
                inner["abstain"] = True
            if field == "sha":
                p["output_sha256"] = "0" * 64
            if field == "extra":
                p["unknown"] = 0
            if field == "nodes":
                p["node_count"] += 1
            if field == "version":
                p["previous_version"]["producer"] = "different"
            with self.subTest(field=field):
                self.receipt.write_text(json.dumps(p))
                self.command(
                    "apply",
                    self.source,
                    "--arch",
                    "yunet",
                    "--receipt",
                    self.receipt,
                    "--out",
                    self.dest,
                    ok=False,
                )
                self.assertFalse(self.dest.exists())
                self.assertFalse(self.marker.exists())

    def test_invalid_receipt(self):
        for s in [
            '{"format":"a","format":"b"}',
            '{"q":NaN}',
            '{"q":Infinity}',
            '{"q":1e9999}',
            "not JSON",
        ]:
            self.receipt.write_text(s)
            self.command(
                "verify",
                self.source,
                "--arch",
                "yunet",
                "--receipt",
                self.receipt,
                ok=False,
            )

    def test_repeat_and_stale_sidecar(self):
        self.command("run", self.source, "--arch", "yunet", "--out", self.dest)
        new = self.root / "second.onnx"
        args = ["run", self.dest, "--arch", "yunet", "--out", new]
        self.assertIn("重複", self.command(*args, ok=False))
        self.dest.write_bytes(self.raw)
        self.assertIn("不符", self.command(*args, ok=False))
        self.assertFalse(new.exists())

    def test_tampered_output(self):
        args = (self.source, "--arch", "yunet", "--out", self.dest)
        self.command("run", *args)
        self.dest.write_bytes(self.output + b"x")
        self.assertIn("位元組", self.command("verify", *args, ok=False))

    def test_no_overwrite_or_partial_artifacts(self):
        self.dest.write_bytes(b"existing")
        self.command(
            "run", self.source, "--arch", "yunet", "--out", self.dest, ok=False
        )
        self.assertEqual(self.dest.read_bytes(), b"existing")
        self.assertFalse(self.marker.exists())
        self.command(
            "run", self.source, "--arch", "yunet", "--out", self.source, ok=False
        )
        self.assertEqual(self.source.read_bytes(), self.raw)
        self.assertFalse(Path(str(self.source) + SUFFIX).exists())

    def test_corrupted_model_cli(self):
        for bad in (b"", b"not onnx"):
            self.source.write_bytes(bad)
            self.command(
                "run", self.source, "--arch", "yunet", "--out", self.dest, ok=False
            )
            self.assertFalse(self.dest.exists())


if __name__ == "__main__":
    unittest.main()
