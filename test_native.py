"""Regression tests for numerical equivalence and standalone inference."""

import tempfile
import unittest
from pathlib import Path

from app import Pipeline
from dataset import decode, images
from engine import MODELS, ROOT, Net, cv2, nms, np
from native import NativeEncoder, NativeSCRFD, proposals
from portrait import PortraitEncoder
from silicon import attributes, indexed_nms


@unittest.skipUnless(
    (ROOT / ".native/libproject_g.dylib").is_file() and (MODELS / "portrait_encoder.onnx").is_file(),
    "build Apple Silicon runtime and source weights first",
)
class KernelTests(unittest.TestCase):
    def test_raw_onnx_matches_native_rectangular_and_edges(self):
        rng = np.random.default_rng(21)
        reference = Net("det_500m.onnx")
        net = NativeSCRFD()
        for h, w in ((32, 32), (32, 352), (256, 256), (640, 640), (704, 992), (1440, 64)):
            im = rng.integers(0, 256, (h, w, 3), dtype=np.uint8)
            blob = cv2.dnn.blobFromImage(im, 1 / 128, mean=(127.5,) * 3, swapRB=True)
            results = net.infer(im)
            expected = reference.run(blob)
            self.assertEqual(len(results), 9)
            for a, b in zip(results, expected, strict=True):
                np.testing.assert_allclose(a, b, rtol=1e-5, atol=3e-5)
        with self.assertRaises(ValueError):
            net.infer(np.zeros((63, 112, 3), np.uint8))
        with self.assertRaises(ValueError):
            net.infer(np.zeros((64, 64, 3), np.float32))

    def test_face_encoder_and_pooled_features(self):
        ref = PortraitEncoder()
        encoder = NativeEncoder()
        rng = np.random.default_rng(1)
        for _ in range(10):
            crop = rng.integers(0, 256, (112, 112, 3), dtype=np.uint8)
            for a, b in zip(encoder.encode(crop), ref.encode(crop), strict=True):
                np.testing.assert_allclose(a, b, atol=4e-5, rtol=1e-5)

    def test_dense_nms_matches_opencv(self):
        rng = np.random.default_rng(100)
        for n in (0, 48, 200, 1500):
            boxes = rng.uniform(-100, 750, (n, 15)).astype(np.float32)
            boxes[:, 2:4] = rng.uniform(3, 450, (n, 2))
            boxes[:, -1] = rng.uniform(0.06, 1, n)
            # Identical scores must preserve candidate order even at cell boundaries.
            boxes[: n // 3, -1] = 0.7
            np.testing.assert_array_equal(indexed_nms(boxes, 640), nms(boxes, 0.05))
        frame = decode(next(images())[2])
        boxes = proposals(NativeSCRFD(), np.tile(frame, (3, 4, 1)), 992, 0.05)
        np.testing.assert_array_equal(indexed_nms(boxes, 896), nms(boxes, 0.05))

    def test_neighborhood_matches_vectorized_reference(self):
        rng = np.random.default_rng(9)
        rows = rng.uniform(1, 450, (700, 15)).astype(np.float32)
        rows[:, -1] = np.linspace(0.99, 0.06, len(rows))
        wh = rows[:, 2:4]
        centers = rows[:, :2] + wh / 2
        logsize = np.log(wh).mean(1)
        idx = np.flatnonzero(rows[:, -1] > 0.3)[:512]
        d = ((centers[:, None, :] - centers[None, idx, :]) ** 2).sum(2) / wh.prod(1)[:, None]
        near = (np.abs(logsize[:, None] - logsize[idx]) < 0.55) & (d > 0.2) & (d < 100)
        weights = near * rows[idx, -1]
        f = attributes(rows)
        np.testing.assert_allclose(f[:, 18], np.log1p(weights.sum(1)), atol=2e-6)
        np.testing.assert_allclose(f[:, 19], weights.max(1), atol=1e-6)

    @unittest.skipUnless((MODELS / "project_g_silicon.npz").exists(), "train new heads first")
    def test_both_modes_share_only_their_own_gallery(self):
        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp)
            frame = decode(next(images())[2])
            img = base / "sample.png"
            self.assertTrue(cv2.imwrite(str(img), frame))
            pipe = Pipeline(base / "db.npz", native=True)
            self.assertEqual(pipe.analyze(np.zeros((360, 640, 3), np.uint8)), [])
            pipe.enroll("Example", [img])
            self.assertEqual(pipe.analyze(frame)[0]["name"], "Example")
            crowd = Pipeline(base / "db.npz", native=True, crowd=True)
            found = crowd.analyze(np.tile(frame, (1, 2, 1)))
            self.assertEqual(len(found), 2)
            self.assertTrue(all(r["name"] == "Example" for r in found))
            with self.assertRaises(ValueError):
                Pipeline(base / "db.npz", portrait=True)


if __name__ == "__main__":
    unittest.main()
