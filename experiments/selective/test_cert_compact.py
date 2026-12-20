"""Synthetic checks for variable-width SiLU student checkpoints, without inference data."""

import hashlib
import json
import sys
import tempfile
import unittest
from copy import deepcopy
from pathlib import Path
from unittest.mock import patch

import numpy as np
import onnx
from onnx import numpy_helper as nh

from . import cert, target
from . import cert_compact as c
from .test_cert import _ray_samples

BASE = Path(__file__).resolve().parents[2]
INPUTS = BASE / "data/selective/compact"
TEMP = BASE / "data/selective/cert"
REPORT = BASE / "reports/selective/cert"


def _synthetic(m, sign=1.0):
    # Force only the first cell's x coordinate to be offset. The second
    # feature slot supplies harmless, score-independent width variation.
    params = {x.name: x for x in m.graph.initializer}
    for suffix in ("weight", "bias"):
        p = params["head0." + suffix]
        a = np.zeros_like(nh.to_array(p))
        matrix = a.reshape(3, 6, -1)
        if suffix == "weight":
            matrix[:, 2, 1] = 0.03
            matrix[:, 4, 0] = 1.0
            matrix[:, 5, 0] = 0.5
        else:
            matrix[:, 0, 0] = 0.35 * sign
            matrix[:, 4, 0] = -4.0
            matrix[:, 5, 0] = 3.0
        p.CopyFrom(nh.from_array(a, p.name))


def _gauge(m):
    prod = {v: n for n in m.graph.node for v in n.output}
    params = {t.name: t for t in m.graph.initializer}
    for i in range(3):
        head = prod[f"head{i}"]
        act = prod[head.input[0]]
        prev = prod[act.input[0]]
        if (
            prev.op_type != "Conv"
            or sum(head.input[0] in n.input for n in m.graph.node) != 1
        ):
            raise ValueError("Unexpected branch pattern")
        for name, axis in [(prev.input[1], 0), (prev.input[2], 0), (head.input[1], 1)]:
            p = params[name]
            p.CopyFrom(nh.from_array(np.flip(nh.to_array(p), axis=axis).copy(), name))
    onnx.checker.check_model(m)


def _compile(m, t, folder):
    src = Path(folder) / "source.onnx"
    out = Path(folder) / "compiled.onnx"
    onnx.save(m, src)
    with patch.object(target, "src", return_value=src):
        dest = target.compile_graph("slim1", t, out)
    changed = onnx.load(dest)
    onnx.checker.check_model(changed)
    if changed.graph.node != m.graph.node:
        raise ValueError("Changed topology")
    if not np.any(t) and dest.read_bytes() != src.read_bytes():
        raise ValueError("Zero is not identity")
    return changed


def _check(k, m, folder):
    t, p = c.propose("slim1", m)
    assert c.verify("slim1", m, t, json.loads(json.dumps(p)))
    assert np.array_equal(c.unfiltered("slim1", m), np.asarray(p["raw"]))
    compiled = _compile(m, t, folder)
    record = {
        "certificate": p,
        "folded_hash": cert._model_id(compiled),
        "accepted": int(np.count_nonzero(t)),
        "identity": m.SerializeToString() == compiled.SerializeToString(),
    }
    if record["identity"] != p["abstain"]:
        raise ValueError(k)
    bounds = []
    for i, g in enumerate(p["groups"]):
        if not np.any(t[i]):
            continue
        original = list(c._readouts(m, i))
        after = list(c._readouts(compiled, i))
        for axis, entry in enumerate(g["axes"]):
            d = []
            for pre, post in zip(original, after, strict=True):
                h = _ray_samples(pre).astype("f")

                def out(args, h=h):
                    kind, b, w, _z, _s, unit, _ = args
                    y = h @ w.astype("f").reshape(4, -1).T + b.astype("f")
                    return cert._coords(kind, y, unit)

                x, size = out(pre)
                y, new_size = out(post)
                np.testing.assert_allclose(new_size, size, rtol=0, atol=1.0e-7)
                if not entry["accepted"]:
                    np.testing.assert_array_equal(y[:, axis], x[:, axis])
                else:
                    d.append(
                        float(
                            np.min(
                                (x[:, axis] / size[:, axis]) ** 2
                                - (y[:, axis] / size[:, axis]) ** 2
                            )
                        )
                    )
            if d:
                gain, _ = cert._bound(d)
                bound = max(a["bound"] for a in entry["trials"])
                if not gain >= bound > cert.EPS:
                    raise AssertionError((k, i, axis, bound, gain))
                bounds.append({"axis": axis, "layer": i, "fp32": gain, "bound": bound})
    record["checks"] = bounds
    _gauge(m)
    u, second = c.propose("slim1", m)
    record["max_gauge"] = float(abs(t - u).max())
    record["max_raw_gauge"] = float(abs(np.array(p["raw"]) - second["raw"]).max())
    if max(record["max_gauge"], record["max_raw_gauge"]) > 1.0e-7:
        raise ValueError("Channel gauge sensitivity")
    return record


class TestSlim(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        if not (INPUTS / "check.onnx").is_file():
            raise unittest.SkipTest("Build original compact structure first")
        cls.m = onnx.load(INPUTS / "check.onnx")

    def test_tamper(self):
        t, p = c.propose("slim1", self.m)
        self.assertTrue(c.verify("slim1", self.m, t, p))
        self.assertFalse(c.verify("other", self.m, t, p))
        self.assertFalse(c.verify("slim1", self.m, np.ones((3, 5)) * 0.01, p))
        edited = deepcopy(p)
        edited["strides"][0] = 4
        self.assertFalse(c.verify("slim1", self.m, t, edited))

    def test_layout(self):
        m = deepcopy(self.m)
        shape = next(a for a in m.graph.initializer if a.name == "head0_shape")
        shape.CopyFrom(
            nh.from_array(np.array([1, 6, 3, 80, 80], dtype=np.int64), shape.name)
        )
        with self.assertRaises(ValueError):
            c.propose("slim1", m)

    def test_synthetic(self):
        x = deepcopy(self.m)
        _synthetic(x)
        plus = c.propose("slim1", x)[0]
        self.assertLess(plus[0, 0], 0.0)
        _synthetic(x, -1)
        minus = c.propose("slim1", x)[0]
        self.assertGreater(minus[0, 0], 0.0)
        np.testing.assert_array_equal(plus[:, 2:], 0.0)
        np.testing.assert_array_equal(minus[:, 2:], 0.0)

    def test_equivalence(self):
        m = deepcopy(self.m)
        _synthetic(m)
        TEMP.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(dir=TEMP) as temp:
            checks = _check("synthetic", m, temp)
        self.assertGreaterEqual(checks["accepted"], 1)
        self.assertGreaterEqual(
            checks["checks"][0]["fp32"], checks["checks"][0]["bound"]
        )

    def test_identity(self):
        t, p = c.propose("slim1", self.m)
        self.assertTrue(p["abstain"])
        self.assertFalse(t.any())
        TEMP.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(dir=TEMP) as temp:
            original = _compile(self.m, t, temp)
        self.assertEqual(original.SerializeToString(), self.m.SerializeToString())


def audit(include_student=False):
    TEMP.mkdir(exist_ok=True, parents=True)
    REPORT.mkdir(exist_ok=True, parents=True)
    rows = {}
    paths = ["check", "full", "manipulation_test"]
    if include_student:
        paths += ["slim1"]
    with tempfile.TemporaryDirectory(dir=TEMP) as folder:
        for key in paths:
            file = INPUTS / ((key if key != "manipulation_test" else "check") + ".onnx")
            m = onnx.load(file)
            if key == "manipulation_test":
                _synthetic(m)
            rows[key] = _check(key, m, folder)
            print(
                key,
                rows[key]["accepted"],
                rows[key]["max_gauge"],
                rows[key]["checks"],
                flush=True,
            )
    name = "slim1.json" if include_student else "compact_templates.json"
    (REPORT / name).write_text(
        json.dumps(
            {
                "module_hash": hashlib.sha256(
                    Path(c.__file__).read_bytes()
                ).hexdigest(),
                "rows": rows,
            },
            indent=2,
            allow_nan=False,
        )
        + "\n"
    )


if __name__ == "__main__":
    if "--audit" in sys.argv:
        audit("--student" in sys.argv)
    else:
        unittest.main()
