"""Regression tests for 17-bin interval bounds, sparse replay, resize and NMS."""

from __future__ import annotations

import copy
import json
import sys
import unittest
from pathlib import Path

import numpy as np
import onnx
from scipy.special import expit

from experiments.adapt import project
from experiments.l4.common import finish
from experiments.selective.common import digest, save
from experiments.selective.public.pg_models import METHODS, active

from . import cert17, low, peers, resolution, study, views
from . import models as m


class Algebra(unittest.TestCase):
    def test_interval_bisection(self):
        rng = np.random.default_rng(681)
        x = rng.normal(0, 2, (51, 68))
        rad = rng.uniform(0, 0.7, x.shape)
        result = cert17.expectation(x, rad)
        for j, extreme in enumerate(result):
            # Independent root of min/max sum(exp(z_i) * (i - mu)).
            left, right = np.zeros_like(extreme), np.full_like(extreme, 16)
            for _ in range(60):
                v = (left + right) * 0.5
                c = m.K - v[:, :, None]
                choose_high = (c < 0) if j == 0 else (c > 0)
                logs = np.where(
                    choose_high,
                    (x + rad).reshape(-1, 4, 17),
                    (x - rad).reshape(-1, 4, 17),
                )
                sign = (c * np.exp(logs)).sum(2)
                left = np.where(sign >= 0, v, left)
                right = np.where(sign < 0, v, right)
            np.testing.assert_allclose(
                extreme, (left + right) * 0.5, atol=1e-12, rtol=0
            )
        with self.assertRaises(ValueError):
            cert17.expectation(x[:, :64], rad[:, :64])

    def test_legacy_basis_and_gauge(self):
        for before, now in zip(project._basis(), m.basis(16), strict=True):
            np.testing.assert_allclose(now, before, atol=1e-12, rtol=0)
        for v in m.basis(17)[:2]:
            self.assertEqual(v.shape, (17, 17))
            np.testing.assert_allclose(v.sum(1), 0, atol=1e-12)

    def test_unmodified_gate(self):
        x = np.zeros((10001, 75), "f")
        x[:, 4] = np.linspace(0.00501, 0.9999, len(x))
        x[:, 5] = np.arange(len(x)) % 3
        x[:, 6] = 8
        x[:, 2:4] = 10
        t = np.zeros((3, 5))
        t[:, 4] = [-0.42, 0.5, -0.01]
        out = m.replay("m6m", x, t)
        y = m.replay("m6m", x, m.ZERO)
        np.testing.assert_array_equal(y[:, :4], out[:, :4])
        self.assertEqual(len(y), int((x[:, 4] > 0.05).sum()))
        self.assertTrue(np.all(out[:, 4] > 0.05))
        with self.assertRaises(ValueError):
            m.replay("m6m", x[:, :6], np.ones((3, 5)) * 0.01)
        self.assertEqual(m.replay("m6l", x[:0]).shape, (0, 6))

    def test_dfl_decode(self):
        rng = np.random.default_rng(99156)
        logits = rng.normal(size=(100, 4, 17))
        d = expit(rng.normal(size=(100, 1)))
        source = np.zeros((100, 75), "f")
        source[:, 6] = 8.0
        source[:, 7:] = logits.reshape(100, 68)
        source[:, 4] = 0.5 + d[:, 0] * 0.2
        source[:, 5] = np.arange(100) % 3
        source[:, 2:4] = 100.0
        t = np.tile([0.012, -0.009, 0.008, -0.004, 0.0], (3, 1))
        a = m.replay("m6l", source, t)
        b = source.copy()
        b[:, 7:] = (logits + rng.uniform(-0.3, 0.3, (100, 4, 1))).reshape(100, 68)
        np.testing.assert_allclose(a, m.replay("m6l", b, t), atol=1e-5, rtol=0)
        np.testing.assert_array_equal(a[:, 4], source[:, 4])

    def test_peer_procedure(self):
        peers.assert_same_method()
        self.assertEqual(peers.peers("m6m"), peers.peers("m6l"))
        self.assertEqual(len(peers.peers("m6m")), 8)
        self.assertFalse(any(peers.family(k) == "YOLOv6" for k in peers.peers("m6l")))

    def test_signed_certificates(self):
        for key in m.KEYS:
            model = onnx.load(m.source(key), load_external_data=False)
            t, proof = cert17.propose(key, model)
            self.assertTrue(cert17.verify(key, model, t, proof))
            self.assertEqual(proof, json.loads(study.proof(key, "cert").read_text()))
            bad = copy.deepcopy(proof)
            bad["groups"][0]["axes"][0]["accepted"] = not bad["groups"][0]["axes"][0][
                "accepted"
            ]
            self.assertFalse(cert17.verify(key, model, t, bad))
            self.assertFalse(cert17.verify(key, model, np.full((3, 5), np.nan), proof))
            del model

    def test_preserved_subgraphs(self):
        locked = study.verify()
        for key, entry in locked["models"].items():
            for arm in METHODS:
                if arm not in active(entry):
                    self.assertEqual(entry[arm]["sha256"], m.SHA[key])
                else:
                    self.assertTrue(
                        all(
                            k.startswith("detect.reg_preds.")
                            for k in entry[arm]["changes"]
                        )
                    )
                    self.assertEqual(
                        entry[arm]["cost"]["all_shape_digest"],
                        entry["before"]["all_shape_digest"],
                    )


class Views(unittest.TestCase):
    def test_windows(self):
        for width in (137, 640, 1024, 1100, 1732):
            for n in (2, 3):
                cuts = views.windows(width, n)
                self.assertEqual(cuts[0][0], 0)
                self.assertEqual(cuts[-1][1], width)
                for j in range(1, n):
                    self.assertGreater(cuts[j - 1][1], cuts[j][0])

    def test_early_stop(self):
        rng = np.random.default_rng(179)
        for count in (0, 1, 47, 48, 100, 5101, 12987):
            a = rng.uniform(0, 1400, (count, 6)).astype("f")
            a[:, 2:4] = rng.uniform(1, 85, (count, 2))
            a[:, 4] = rng.integers(1, 91, count) / 100
            raw = a[a[:, 4] > 0.05]
            baseline = finish(raw)[:, :5]
            np.testing.assert_array_equal(
                low.suppress(raw[:, :5], 0.05, True), baseline
            )
            extended = low.suppress(a[:, :5], 0.005, False)
            np.testing.assert_array_equal(extended[: len(baseline)], baseline)

    def test_mirror(self):
        class Fixed:
            def __call__(self, _im):
                return np.array([[31, 18, 12, 15, 0.85, 0]], "f"), 1.0

        a, scale, n = views.predict(Fixed(), np.zeros((81, 154, 3), "u1"), "f640")
        self.assertEqual((a[0, 0], scale, n), (111.0, 1.0, 1))

    def test_shapes(self):
        for key in views.SOURCE:
            p = views.SOURCE[key]
            x = p.read_bytes()
            source = onnx.load_model_from_string(x)
            for h, w in [(640, 640), (960, 1280)]:
                b, meta = resolution.resize(key, x, h, w)
                g = onnx.load_model_from_string(b).graph
                self.assertEqual(len(g.node), len(source.graph.node))
                self.assertEqual(
                    meta["estimated_mac"],
                    resolution.BASE_MAC[key] * (1 if h == 640 else 3),
                )
                self.assertEqual(len(meta["constant_edits"]), 0 if key == "y7" else 20)
                for u, v in zip(g.initializer, source.graph.initializer, strict=True):
                    if h == 640 or u.name not in meta["constant_edits"]:
                        self.assertTrue(u == v, u.name)
                del b, g
            with self.assertRaises(ValueError):
                resolution.resize(key, x, 777, 640)
            del source, x


if __name__ == "__main__":
    suite = unittest.defaultTestLoader.loadTestsFromModule(sys.modules[__name__])
    res = unittest.TextTestRunner(verbosity=2).run(suite)
    if not res.wasSuccessful() or res.testsRun != 11:
        raise SystemExit(1)
    save(
        m.OUT / "unit_tests.json",
        {
            "tests": res.testsRun,
            "failures": 0,
            "script_sha256": digest(Path(__file__)),
            "freeze_sha256": digest(study.FREEZE),
            "scope": "Synthetic and structural checks only.",
        },
    )
