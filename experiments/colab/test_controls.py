"""Tests of architecture isolation, weight grouping and the revised selection rule."""

import json
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch
from zipfile import ZipFile

import numpy as np
import onnx

from dataset import decode
from experiments.frontier.collect import Detector
from experiments.frontier.runtime import Session
from experiments.single.cache import tensor
from experiments.single.dataset import VAL, names

from . import guard
from .audit import KEY, ROOT, SOURCE, structural
from .benchmark import candidates, verify
from .controls import read
from .mechanism import crossover
from .panels import PRIOR
from .selector import choose, dev_slice


class Controls(unittest.TestCase):
    def test_frozen_cache_resolves_once(self):
        verify()
        keys = [k for k, p in candidates("wider") if len(p) == 3226]
        self.assertEqual(
            keys, ["selected", "stock", "motion", "balanced", "yolo5m", "yolo11m", "robust", "protected"]
        )

    def test_selection(self):
        def trial(e, m, h, u, n=2):
            return {"wider": {"ap": [0, e, m, h]}, "ufdd": {"ap": [u], "empty_false": n}}

        controls = {
            "original": trial(0.8, 0.7, 0.6, 0.5),
            "lower": trial(0.79, 0.72, 0.65, 0.8),
            "better": trial(0.81, 0.7, 0.61, 0.55),
            "more_alarms": trial(0.9, 0.8, 0.8, 0.85, 3),
        }
        winner, stats = choose(controls, "original")
        self.assertEqual(winner, "better")
        self.assertFalse(stats["lower"]["eligible"])
        self.assertFalse(stats["more_alarms"]["eligible"])
        self.assertEqual(read("selector")["retained"], "111")
        self.assertFalse(read("selector")["comparison"]["121"]["eligible"])

    def test_holdout(self):
        known = set()
        for domain in ["wider", "ufdd"]:
            for begin, count in [(0, 64), (64, 128), (192, 160), (352, 160)]:
                samples = dev_slice(domain, begin, count)
                self.assertFalse(set(samples) & known)
                known.update(samples)
        extra = json.loads((ROOT / "audit_oi.json").read_text())
        self.assertEqual(len(extra), 512)
        for p in (PRIOR / "oi.json", PRIOR / "extra.json", ROOT / "oi.json"):
            previous = json.loads(p.read_text())
            self.assertFalse(set(extra) & set(previous))
            self.assertFalse(set(extra.values()) & set(previous.values()))
        uf = json.loads((ROOT / "audit_ufdd.json").read_text())
        self.assertEqual(len(uf), 512)
        self.assertFalse(set(uf.values()) & set(json.loads((ROOT / "ufdd.json").read_text()).values()))

    def test_gate(self):
        b = {"wider": {"ap": [0, 0.93, 0.9, 0.8]}, "ufdd": {"ap": [0.7], "empty_false": 3}}
        alarms = {"wider": b["wider"], "ufdd": {"ap": [0.8], "empty_false": 4}}
        dropped = {"wider": {"ap": [0, 0.929, 0.94, 0.86]}, "ufdd": b["ufdd"]}
        self.assertTrue(guard.delta(b, b)["eligible"])
        self.assertFalse(guard.delta(alarms, b)["eligible"])
        self.assertFalse(guard.delta(dropped, b)["eligible"])
        self.assertEqual(guard.group("bbox_head.scales.1.scale"), 2)
        self.assertEqual(guard.group("bbox_head.stride_cls.0.weight"), 1)
        self.assertEqual(guard.group("bbox_head.cls_stride_convs.0.1.conv.weight"), 0)

    def test_replay_geometry(self):
        with (
            TemporaryDirectory() as t,
            patch.object(guard, "ROOT", Path(t)),
            patch.object(
                guard, "Session", lambda key, size, c, file: Session(key, size, False, file=file)
            ),
        ):
            (Path(t) / "fixed.onnx").symlink_to(ROOT / "restored_topology.onnx")
            self.assertEqual(guard.interpolate(guard.MAIN), onnx.load(SOURCE))
            self.assertEqual(guard.interpolate(guard.FIXED), onnx.load(ROOT / "restored_topology.onnx"))
            with ZipFile(VAL) as z:
                img = decode(z.read("WIDER_val/images/" + names("val")[1]))
            x, roi = tensor(img)
            trace, a, b = guard.instrument(0.25)
            arms = dict(guard.decode_grid(trace.run(x), a, b, roi))
            for key in [(0.0, 0.0), (1.0, 0.25), (0.25, 1.0)]:
                path = Path(t) / "full.onnx"
                onnx.save(guard.interpolate((0.25, *key)), path)
                self.assertEqual(structural(path, [1, 1, 1])["budget"]["conv_mac"], 44875673600)
                expected = Detector(KEY, 640, False, file=path)(img)[:, [0, 1, 2, 3, -1]]
                np.testing.assert_allclose(arms[key], expected, atol=0.0002)

    def test_identical_crossover(self):
        rng = np.random.default_rng(109)
        scores = [rng.random((1, n, 1), dtype="f") * 0.03 for n in (12800, 3200, 800)]
        scores[1][0, 16, 0] = 0.8
        dist = [np.ones((1, n, 4), "f") for n in (12800, 3200, 800)]
        out = crossover([*scores, *dist, scores[1], dist[1]], (1.0, 0, 0))
        for rows in out.values():
            np.testing.assert_array_equal(rows, out["old"])
