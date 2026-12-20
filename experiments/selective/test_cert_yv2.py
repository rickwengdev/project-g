"""Synthetic and algebraic checks on the supplementary 4/8/16 decoder only."""

import hashlib
import json
import sys
import tempfile
import unittest
from copy import deepcopy
from pathlib import Path

import numpy as np
import onnx
from onnx import numpy_helper as nh
from scipy.special import expit

from . import cert as c
from . import cert_yv2 as v
from .frontier import yv2
from .test_cert import (
    _dense_values,
    _mirror_lp,
    _ray_samples,
    _slack,
    _uncertainty_radius,
)

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "data/selective/cert"
REPORT = ROOT / "reports/selective/cert"


def _perturb(m):
    tensors = {t.name: t for t in m.graph.initializer}
    prod = {s: n for n in m.graph.node for s in n.output}
    for i in range(3):
        head = next(
            n
            for n in m.graph.node
            if n.op_type == "Conv" and n.input[1] == f"model.34.m.{i}.weight"
        )
        source = head.input[0]
        act = prod[source]
        prev = prod[act.input[0]]
        if (
            act.op_type != "Mul"
            or prev.op_type != "Conv"
            or prod[act.input[1]].op_type != "Sigmoid"
            or prod[act.input[1]].input[0] != act.input[0]
            or sum(source in n.input for n in m.graph.node) != 1
        ):
            raise ValueError("Unsupported permutation path")
        for n, axis in [(prev.input[1], 0), (prev.input[2], 0), (head.input[1], 1)]:
            a = nh.to_array(tensors[n])
            tensors[n].CopyFrom(nh.from_array(np.flip(a, axis=axis).copy(), n))
    onnx.checker.check_model(m)


class Yv2(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        if not yv2.models()["yv2"].exists():
            raise unittest.SkipTest("Install the supplementary YOLO-FaceV2 graph")
        cls.model = onnx.load(yv2.source("yv2"))

    def test_sizes_and_reference(self):
        t, p = v.propose("yv2", self.model)
        self.assertEqual(p["strides"], [4, 8, 16])
        self.assertFalse(np.any(t[:, 2:]))
        np.testing.assert_allclose(
            p["raw"], v.unfiltered("yv2", self.model), atol=0, rtol=0
        )
        self.assertTrue(v.verify("yv2", self.model, t, json.loads(json.dumps(p))))
        for level, group in enumerate(p["groups"]):
            for axis in group["axes"]:
                for trial in axis["trials"]:
                    self.assertEqual(trial["levels"][0]["stride"], 4 << level)

    def test_rendered_formula(self):
        rng = np.random.default_rng(441961)
        synthetic = rng.normal(size=(540, 6))
        synthetic[:, 4:] = 3.0
        raw = np.zeros((len(synthetic), 18), "f")
        raw[:, 4] = 0.85
        raw[:, 5:7] = np.tile([[i, j] for i in range(3) for j in range(3)], (60, 1))
        raw[:, 7:9] = rng.integers(1, 38, (len(synthetic), 2))
        raw[:, 9] = 1.0
        raw[:, 12:] = synthetic
        t, _ = v.propose("yv2", self.model)
        pred = yv2.replay("yv2", raw, t)
        for level in range(3):
            for anchor in range(3):
                mask = (raw[:, 5] == level) & (raw[:, 6] == anchor)
                z = v._project(
                    level, anchor, raw[mask, 12:16].astype("d"), t[level, :2]
                )
                p = expit(z)
                wh = (2 * p[:, 2:4]) ** 2 * yv2.ANCHORS[level, anchor]
                xy = (2 * p[:, :2] - 0.5 + raw[mask, 7:9]) * (4 << level) - 0.5 * wh
                np.testing.assert_allclose(
                    pred[mask, :4], np.column_stack([xy, wh]), atol=8.0e-5, rtol=1.0e-6
                )

    def test_reject_tamper(self):
        t, p = v.propose("yv2", self.model)
        for which in ("step", "anchor", "bound", "state"):
            copy = deepcopy(p)
            if which == "anchor":
                copy["anchors_px"][0][0][0] = 8.0
            if which == "step":
                copy["theta"][2][0] = 0.001
            if which == "bound":
                copy["groups"][1]["axes"][1]["trials"][0]["bound"] += 0.001
            if which == "state":
                copy["groups"][0]["axes"][1]["accepted"] = False
            self.assertFalse(v.verify("yv2", self.model, t, copy))
        other = deepcopy(self.model)
        q = next(x for x in other.graph.initializer if x.name == "onnx::Mul_1589")
        q.CopyFrom(nh.from_array((nh.to_array(q) * 1.1).astype("f"), q.name))
        self.assertFalse(v.verify("yv2", other, t, p))
        self.assertFalse(v.verify("yv2", self.model, np.zeros((3, 5)), p))

    def test_input_permutation(self):
        m = deepcopy(self.model)
        _perturb(m)
        t, p = v.propose("yv2", self.model)
        u, r = v.propose("yv2", m)
        self.assertFalse(v.verify("yv2", m, t, p))
        np.testing.assert_allclose(u, t, atol=1.0e-10, rtol=0)
        np.testing.assert_allclose(r["raw"], p["raw"], atol=1.0e-10, rtol=0)

    def test_zero_classifier(self):
        m = deepcopy(self.model)
        for par in m.graph.initializer:
            if par.name.startswith("model.34.m.") and par.name.endswith(
                ("weight", "bias")
            ):
                data = nh.to_array(par).copy()
                data.reshape(3, 6, -1)[:, 4:] = 0.0
                par.CopyFrom(nh.from_array(data, par.name))
        t, p = v.propose("yv2", m)
        self.assertTrue(p["abstain"])
        self.assertFalse(t.any())
        self.assertTrue(v.verify("yv2", m, t, p))


def motion(args, changed, features):
    _, b, w, _, _, unit, _ = args
    _, b1, w1, _, _, _, _ = changed

    def run(weight, bias):
        logits = features.astype("f") @ weight.astype("f").reshape(
            4, -1
        ).T + bias.astype("f")
        return c._coords("anchor", logits, unit)

    old, size = run(w, b)
    new, extent = run(w1, b1)
    return np.stack([old / size, (new - old) / size, 0.5 * (extent / size - 1.0)], 1)


def audit():
    DATA.mkdir(parents=True, exist_ok=True)
    REPORT.mkdir(parents=True, exist_ok=True)
    key = "yv2"
    m = onnx.load(yv2.source(key))
    t, p = v.propose(key, m)
    assert v.verify(key, m, t, json.loads(json.dumps(p)))
    with tempfile.TemporaryDirectory(dir=DATA) as d:
        path = Path(d) / "checked.onnx"
        yv2.compile_model(key, t, path)
        changed = onnx.load(path)
        onnx.checker.check_model(changed)
        assert m.graph.node == changed.graph.node
        newhash = hashlib.sha256(path.read_bytes()).hexdigest()
        yv2.compile_model(key, np.zeros_like(t), path)
        assert path.read_bytes() == m.SerializeToString()
    rows = []
    witness = []
    for i, group in enumerate(p["groups"]):
        orig = list(v._readouts(m, i))
        mod = list(v._readouts(changed, i))
        for axis, a in enumerate(group["axes"]):
            shifts = []
            for j, (args, after) in enumerate(zip(orig, mod, strict=True)):
                unit = args[5]
                kind, b, w, z, s, unit, _ = args
                pair = _mirror_lp(kind, j, b, w, z, s, unit, axis)
                if pair is not None:
                    h = np.stack([_dense_values(row, w[0].size) for row in pair])
                    result = motion(args, after, h)
                    logits = h @ s.reshape(2, -1).T + z
                    np.testing.assert_allclose(
                        logits[0], logits[1], atol=1.0e-6, rtol=0
                    )
                    assert (expit(logits).prod(1) >= 0.55).all()
                    nom = np.zeros((2, 2))
                    nom[:, axis] = [0.04, -0.04]
                    np.testing.assert_allclose(result[:, 0], nom, atol=1.0e-6, rtol=0)
                    _, dim = c._coords("anchor", h @ w.reshape(4, -1).T + b, unit)
                    np.testing.assert_allclose(dim[0], dim[1], atol=1.0e-6)
                    e, d, extent = result[:, :, axis].T
                    witness.append(
                        {
                            "level": i,
                            "anchor": j,
                            "axis": axis,
                            "points": pair,
                            "score_lower_bound": float(expit(logits).prod(1).min()),
                            "normalized_loss_increase": (
                                (e + d) ** 2 + extent**2 - e**2
                            ).tolist(),
                            "accepted": a["accepted"],
                        }
                    )
                # Test the real, jointly folded affine outputs, including the untouched axes.
                h = _ray_samples(args)
                e, d, extent = motion(args, after, h)[:, :, axis].T
                if not a["accepted"]:
                    assert np.all(d == 0.0) and np.all(extent == 0.0)
                    continue
                trial = next(z for z in a["trials"] if z["step"] == a["step"])
                range_ = trial["levels"][0]["intervals"][j]
                for (lower, upper), actual in zip(range_, [e, d, extent], strict=True):
                    assert lower <= actual.min() <= actual.max() <= upper
                shifts.append(float(np.min(e**2 - (e + d) ** 2 - extent**2)))
            if a["accepted"]:
                fp32, _ = c._bound(shifts)
                assert fp32 > trial["bound"] > c.EPS
                rows.append(
                    {
                        "level": i,
                        "axis": axis,
                        "step": a["step"],
                        "bound": trial["bound"],
                        "fp32": fp32,
                        "radius": _uncertainty_radius(trial),
                        "free_anchor_bound": _slack(trial, arbitrary=True),
                    }
                )
    _perturb(m)
    u, r = v.propose(key, m)
    comparison = {
        "hash": newhash,
        "module_hash": hashlib.sha256(Path(v.__file__).read_bytes()).hexdigest(),
        "accepted": len(rows),
        "decisions": 6,
        "zero_is_identity": True,
        "levels": rows,
        "max_gauge": float(np.max(abs(u - t))),
        "max_raw_gauge": float(np.max(abs(np.asarray(r["raw"]) - p["raw"]))),
        "counterexamples": len(witness),
        "accepted_mirror_checks": sum(w["accepted"] for w in witness),
        "accepted_mirror_regressions": sum(
            w["accepted"] and max(w["normalized_loss_increase"]) > 0 for w in witness
        ),
        "witnesses": witness,
    }
    print({k: a for k, a in comparison.items() if k != "witnesses"})
    (REPORT / "yv2.json").write_text(
        json.dumps({"certificate": p, "checks": comparison}, allow_nan=False, indent=2)
        + "\n"
    )


if __name__ == "__main__":
    if "--audit" in sys.argv:
        audit()
    else:
        unittest.main()
