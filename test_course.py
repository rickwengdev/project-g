"""Integration tests using local course weights and the fixed demo split."""
import tempfile
import unittest
from pathlib import Path
from app import Pipeline, demo_frames, read_image
from course_demo import preview
from engine import cv2, np, MODELS, DATA
from model import DeepAge


@unittest.skipUnless((MODELS / "deep_age.npz").exists(), "Run Train.cmd first")
class CourseTests(unittest.TestCase):
    def test_demo(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "temp.npz"
            pipe = Pipeline(path, deep_age=True)
            frames, known, unknown = demo_frames()
            pipe.db = {"Demo": pipe.pool(np.stack([pipe.encode_one(i) for i in frames]))}
            for im, label in ((known, "matched"), (unknown, "unknown")):
                _, results = preview(pipe, im)
                row = results[0]
                self.assertEqual(row["status"], label)
                self.assertEqual(row["age_model"], "residual_mlp")
                lo, hi = row["age_interval"]
                self.assertTrue(0 <= lo <= row["estimated_age"] <= hi <= 110)
            self.assertFalse(path.exists())

    def test_unicode(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "中文 相片.png"
            im = np.full((24, 24, 3), 153, dtype=np.uint8)
            path.write_bytes(cv2.imencode(".png", im)[1].tobytes())
            np.testing.assert_array_equal(im, read_image(path))

    def test_mlp(self):
        head = DeepAge()
        with np.load(DATA / "features_int8.npz") as data:
            ix = np.flatnonzero(np.isfinite(data["base"]))[:8]
            inputs = [data[k][ix] for k in ("v", "z", "base")]
        pred = head.estimate(*inputs)
        self.assertEqual(pred.shape, (8,))
        np.testing.assert_allclose(pred, [head.estimate(*row) for row in zip(*inputs)], atol=.001)
