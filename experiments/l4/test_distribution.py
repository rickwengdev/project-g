"""Data-free regression tests, with an opt-in graph audit using old fit/dev only."""

import json
import sys
import tempfile
import unittest
from zipfile import ZipFile

import numpy as np
import onnx
from scipy.special import expit, logit, softmax

from . import distribution as d

RULE = np.array(
    [
        [0.017, -0.03, 0.04, 0.06, 0.08],
        [-0.02, 0.03, -0.07, 0.02, -0.12],
        [0.01, 0.025, 0.03, -0.045, 0.13],
    ]
)
ZERO = np.zeros_like(RULE)


def synthetic():
    z = np.tile(np.arange(16), (3, 4, 1))
    centers = np.array([0.8, 2.0, 5.0])
    logits = (-0.5 * (z - centers[:, None, None]) ** 2 / 0.5).astype("f")
    distances = softmax(logits, axis=2) @ d.BINS
    rows = np.zeros((3, 71), "f")
    rows[:, :2] = 100 - distances[:, :2]
    rows[:, 2:4] = distances[:, :2] + distances[:, 2:]
    rows[:, 4] = [0.1, 0.6, 0.91]
    rows[:, 5] = np.arange(3)
    rows[:, 6] = 1
    rows[:, 7:] = logits.reshape(3, 64)
    return rows


class TestTransport(unittest.TestCase):
    def test_gate(self):
        a = synthetic()
        t = ZERO.copy()
        t[:, 4] = RULE[:, 4]
        expected = expit(d.PIVOT + (1 + t[:, 4]) * (logit(a[:, 4]) - d.PIVOT))
        pred = d.replay("yolo8n", a, t)
        np.testing.assert_allclose(expected, pred[:, 4], atol=1e-7)
        np.testing.assert_array_equal(pred[:, :4], a[:, :4])
        self.assertTrue(np.all(pred[:, 4] > d.LOW))

    def test_signs(self):
        a = synthetic()
        t = ZERO.copy()
        t[:, :2] = [0.02, -0.015]
        x = d.replay("yolo11m", a, t)
        pos = x[:, :2] + x[:, 2:4] / 2
        self.assertTrue(np.all(pos[:, 0] > 100))
        self.assertTrue(np.all(pos[:, 1] < 100))
        t = ZERO.copy()
        t[:, 2:4] = [0.03, -0.025]
        x = d.replay("yolo12s", a, t)
        self.assertTrue(np.all(x[:, 2] > a[:, 2]))
        self.assertTrue(np.all(x[:, 3] < a[:, 3]))
        np.testing.assert_array_equal(x[:, 4:], a[:, 4:6])
        np.testing.assert_allclose(x[:, :2] + x[:, 2:4] / 2, 100, atol=2e-5)

    def test_empty_or_identity(self):
        a = synthetic()
        for k in d.KEYS:
            np.testing.assert_array_equal(d.replay(k, a, ZERO), a[:, :6])
            self.assertEqual(d.replay(k, a[:0], RULE).shape, (0, 6))
            with self.assertRaises(ValueError):
                d.replay(k, a[:, :6], RULE)

    def test_guardrails(self):
        for invalid in [
            np.zeros((5, 3)),
            np.full((3, 5), np.nan),
            np.full((3, 5), -1.0),
        ]:
            with self.assertRaises(ValueError):
                d.replay("yolo11s", synthetic(), invalid)
        with self.assertRaises(KeyError):
            d.replay("foo", synthetic(), RULE)

    def test_jacobian(self):
        a = synthetic()[:, 7:].reshape(-1, 4, 16).astype("d")
        t = d._bias(RULE)
        p = softmax(a, axis=2)
        derivative = np.sum(p * (d.BINS - (p @ d.BINS)[:, :, None]) * t, axis=-1)
        step = 1e-5
        numeric = (
            (softmax(a + t * step, axis=2) - softmax(a - t * step, axis=2)) @ d.BINS
        ) / (2 * step)
        np.testing.assert_allclose(derivative, numeric, rtol=1e-6, atol=1e-8)


def audit(key, coreml):
    from dataset import decode
    from experiments.robust.data import sources

    imgs = []
    for domain, part, count in [("wider", "fit", 2), ("ufdd", "dev", 1)]:
        path, files = sources(domain, part)
        with ZipFile(path) as z:
            imgs.extend(decode(z.read(n)) for n in list(files.values())[:count])
    with tempfile.TemporaryDirectory(dir=d.ROOT) as tmp:
        dest = d.Path(tmp) / "compiled.onnx"
        d.compile_model(key, RULE, dest)
        src = onnx.load(d.source(key))
        tgt = onnx.load(dest)
        edits = []
        for s, t in zip(src.graph.initializer, tgt.graph.initializer, strict=True):
            if t != s:
                assert (
                    s.name == t.name and s.dims == t.dims and s.data_type == t.data_type
                )
                edits.append(s.name)
                t.CopyFrom(s)
        assert len(edits) == 9 and src == tgt
        nodes = len(src.graph.node)
        del src, tgt
        orig = d.capture(key, coreml, path=d.source(key))
        plain = np.vstack([orig(im) for im in imgs])
        del orig
        probe = d.capture(key, coreml)
        a = np.vstack([probe(im) for im in imgs])
        del probe
        net = d.capture(key, coreml, path=dest)
        pred = np.vstack([net(im) for im in imgs])
        del net
        replay = d.replay(key, a, RULE)
    assert len(a) > 0 and a.shape == (len(plain), 71) and replay.shape == pred.shape
    np.testing.assert_allclose(a[:, :6], plain, atol=0.01, rtol=0)
    np.testing.assert_allclose(pred[:, :4], replay[:, :4], atol=0.01, rtol=0)
    np.testing.assert_allclose(pred[:, 4:], replay[:, 4:], atol=0.0001, rtol=0)
    wh = a[:, 2:4].astype("d").clip(1e-5)
    move = ((replay[:, :2] - a[:, :2]) + 0.5 * (replay[:, 2:4] - wh)) / wh
    scale = np.log(replay[:, 2:4].clip(1e-5) / wh)
    err = np.column_stack([move, scale]) - RULE[a[:, 5].astype(int), :4]
    return {
        "key": key,
        "source": d.ASSETS[key][0],
        "sha256": d.digest(d.source(key)),
        "graph_nodes": nodes,
        "changed_initializers": edits,
        "rows_by_stride": np.bincount(a[:, 5].astype(int), minlength=3).tolist(),
        "max_abs_probe": float(np.abs(a[:, :6] - plain).max()),
        "max_abs_xywh_px": float(np.abs(pred[:, :4] - replay[:, :4]).max()),
        "max_abs_score": float(np.abs(pred[:, 4] - replay[:, 4]).max()),
        "median_abs_rule_residual": np.median(abs(err), axis=0).tolist(),
    }


def validate(coreml):
    d.ROOT.mkdir(parents=True, exist_ok=True)
    d.OUT.mkdir(parents=True, exist_ok=True)
    tag = "coreml" if coreml else "cpu"
    result = {
        "rule": RULE.tolist(),
        "provider": tag,
        "images": "First two WIDER train fit + first UFDD dev. No tuning or AP.",
        "median_abs_rule_residual": "Difference of achieved vs requested dx,dy,log width ratio,log height ratio. DFL approximation.",
        "models": {},
    }
    for k in d.KEYS:
        record = audit(k, coreml)
        result["models"][k] = record
        print(
            k,
            record["rows_by_stride"],
            record["max_abs_xywh_px"],
            record["max_abs_score"],
            flush=True,
        )
    (d.OUT / f"{tag}.json").write_text(json.dumps(result, indent=2) + "\n")


if __name__ == "__main__":
    if "--audit" in sys.argv:
        validate("--coreml" in sys.argv)
    else:
        unittest.main()
