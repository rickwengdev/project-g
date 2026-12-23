import os
import tempfile
import unittest
from pathlib import Path

from app import Pipeline, draw, load_db, save_db, usable
from dataset import DATA, decode, images, partitions
from engine import TEMPLATE, Detector, aligned, cv2, np
from evaluate import identification
from model import Heads, centroid
from protocol import trials
from train import cutoff
from wider import match, summarize


class TestWorkflow(unittest.TestCase):
    def test_split_integrity(self):
        with np.load(DATA / "features_int8.npz") as f:
            ids = f["ids"]
        parts = partitions(ids)
        np.testing.assert_array_equal(np.sort(np.concatenate(parts)), np.arange(len(ids)))
        seen = set()
        for subset in parts:
            names = set(ids[subset])
            self.assertFalse(names & seen)
            seen |= names
        for e, q, y in trials(ids):
            self.assertFalse(set(e.ravel()) & set(q))
            self.assertTrue((ids[e] == ids[e[:, 0], None]).all())
            self.assertTrue((ids[e[y[y >= 0], 0]] == ids[q[y >= 0]]).all())
            self.assertFalse(set(ids[q[y < 0]]) & set(ids[e.ravel()]))

    def test_gallery(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "nested" / "gallery.npz"
            v = np.arange(513, dtype=np.float32)
            save_db(path, "version", {"單元測試": v})
            if os.name == "posix":
                self.assertEqual(path.stat().st_mode & 0o077, 0)
            np.testing.assert_equal(load_db(path, "version")["單元測試"], v)
            with self.assertRaises(ValueError):
                load_db(path, "changed")
            save_db(path, "version", {})
            self.assertEqual(load_db(path, "version"), {})

    def test_empty_and_enrollment(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp)
            pipeline = Pipeline(path / "db.npz")
            blank = np.zeros((320, 640, 3), np.uint8)
            self.assertEqual(pipeline.analyze(blank), [])
            with self.assertRaises(ValueError):
                pipeline.encode_one(blank)
            self.assertFalse(usable(np.zeros(15)))
            img = decode(next(images())[2])
            cv2.imwrite(str(path / "probe.png"), img)
            pipeline.enroll("範例", [path / "probe.png"])
            with self.assertRaises(ValueError):
                pipeline.enroll("範例", [path / "probe.png"])
            result = Pipeline(path / "db.npz").analyze(img)
            self.assertEqual(result[0]["name"], "範例")
            self.assertEqual(draw(img, result).shape, img.shape)
            lo, hi = result[0]["age_interval"]
            self.assertTrue(lo <= result[0]["estimated_age"] <= hi)

    def test_alignment(self):
        face = np.r_[np.zeros(4), TEMPLATE.flatten(), 1.0]
        grid = np.arange(112 * 112, dtype=np.uint8).reshape(112, 112)
        np.testing.assert_array_equal(aligned(grid, face), grid)
        with self.assertRaises(ValueError):
            Detector("yolo", 320)

    def test_operating_point(self):
        chosen = cutoff(np.array([0.5, 0.5, 0.4, 0.3]), 0.25)
        self.assertGreater(chosen, 0.5)
        score = np.array([[0.7, 0.1], [-np.inf, -np.inf], [0.8, 0.3], [0.4, 0.1]])
        result, _ = identification(score, np.array([0, 0, -1, -1]), 0.6)
        self.assertEqual(result["rank1"], 0.5)
        self.assertEqual(result["fpir"], 0.5)
        self.assertEqual(result["missed_known"], 1)

    def test_matching_duplicates_and_invalid(self):
        boxes = np.array([[2, 2, 10, 10, 0.9], [2, 2, 10, 10, 0.8], [40, 40, 8, 8, 0.7]])
        gt = np.array([[2, 2, 10, 10, 0], [40, 40, 8, 8, 1]])
        values = match(boxes, gt)
        self.assertEqual(values, [[0.9, 1], [0.8, 0]])
        result = summarize(values, 1, 0.75)
        self.assertEqual(result["precision"], 0.5)
        self.assertEqual(result["recall"], 1.0)

    def test_batch_and_single(self):
        h = Heads()
        with np.load(DATA / "features_int8.npz") as f:
            v, z, raw = f["v"][:4], f["z"][:4], f["base"][:4]
        desc = h.descriptor(v)
        np.testing.assert_allclose(desc[0], h.descriptor(v[0]), atol=1e-6)
        prototype = centroid(desc)
        self.assertAlmostEqual(float(np.linalg.norm(prototype[:512])), 1.0, places=5)
        self.assertAlmostEqual(
            float(h.estimate(v, z, raw)[0]), float(h.estimate(v[0], z[0], raw[0])), places=5
        )
        sims = h.compare(desc, desc)
        np.testing.assert_allclose(sims, sims.T, atol=1e-6)


if __name__ == "__main__":
    unittest.main()
