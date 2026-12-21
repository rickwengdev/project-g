import json
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from . import box_rule as api
from . import fewshot


class TestBoxRule(unittest.TestCase):
    def setUp(self):
        p = np.array([[13, 12, 20, 18, 0.92], [137, 87, 44, 57, 0.75]], "f")
        self.p = p
        self.delta = np.array([0.01, 0.065, 0.12, -0.22])
        self.b = fewshot.apply(p, {"delta": self.delta})[:, :4].astype("d")

    def test_direct(self):
        samples = [(str(i), self.p, self.b) for i in range(16)]
        ref = fewshot.estimate(
            [fewshot.offset(p, (b, np.ones(len(b), bool))) for _, p, b in samples]
        )
        for method in api.METHODS:
            rule = api.estimate(samples, "y7", method)
            np.testing.assert_allclose(rule["delta"], ref, atol=1.0e-7)
            self.assertEqual(rule["status"], "applied")
            with TemporaryDirectory() as folder:
                path = Path(folder) / "recipe.json"
                path.write_text(json.dumps(rule))
                self.assertEqual(api.load(path), rule)
                self.assertRaises(ValueError, api.load, path, "y5n")
                self.assertRaises(ValueError, api.load, path, None, "delta-grid")
                run = api.adapt(lambda _: self.p, rule)
                q = run(None)
                np.testing.assert_allclose(q[:, :4], self.b, atol=1.0e-5)
                np.testing.assert_array_equal(q[:, 4], self.p[:, 4])
                path.write_text(json.dumps({**rule, "source_sha256": "changed"}))
                self.assertRaises(ValueError, api.load, path)

    def test_not_enough(self):
        r = api.estimate([("same", self.p, self.b)] * 10, "y7", "presence")
        self.assertEqual(r["status"], "not_enough_scenes")
        self.assertEqual(r["matched_scenes"], 1)
        self.assertEqual(r["delta"], [0.0, 0.0, 0.0, 0.0])
        src = object()
        self.assertIs(api.adapt(src, r), src)
        q = api.estimate([("q", self.p, self.b)], "y7")
        self.assertEqual(q["status"], "too_few_matches")
        self.assertRaises(ValueError, api.estimate, [], "y7")

    def test_files(self):
        with TemporaryDirectory() as folder:
            f = Path(folder) / "train.jsonl"
            image = f.parent / "one.jpg"
            image.write_bytes(b"unit")
            row = {"image": "one.jpg", "boxes_xywh": self.b.tolist()}
            f.write_text(json.dumps(row))
            _, seen, boxes = next(api.labels(f, lambda p: p))
            self.assertEqual(seen, image.resolve())
            np.testing.assert_array_equal(boxes, self.b)
            f.write_text((json.dumps(row) + "\n") * 2)
            with self.assertRaises(ValueError):
                list(api.labels(f, lambda q: q))
            f.write_text(
                json.dumps({"image": "one.jpg", "boxes_xywh": [[1, 1, 0, -2]]})
            )
            with self.assertRaises(ValueError):
                list(api.labels(f, lambda q: q))
            self.assertRaises(FileExistsError, api.fit, f, f, "y7", "direct", None)
