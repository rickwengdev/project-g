import json
import tempfile
import unittest
from pathlib import Path

from app import Pipeline, save_db
from curate import decisions, overlap_mask, sample_weights
from dataset import DATA, decode, images, partitions
from engine import MODELS, REPORTS, Net, cv2, np
from portrait import TAPS, PortraitEncoder, PortraitHeads
from train_portrait import pretrain


class DatasetChecks(unittest.TestCase):
    def test_ambiguity_and_duplicates(self):
        # Two copies with different ages, two identical labels, a miss and a conflict.
        x = np.eye(4)[[0, 0, 1, 1, 2, 3]]
        status = decisions(
            np.array([0, 0, 1, 1, 2, 3]),
            np.array([15, 33, 40, 40, 51, 71]),
            x,
            np.zeros((6, 8), np.uint8),
            np.array([1, 0.9, 0.8, 0.9, 0, 1]),
            np.array([False] * 5 + [True]),
        )
        self.assertEqual(
            list(status),
            [
                "ambiguous_pair",
                "ambiguous_pair",
                "near_duplicate",
                "keep",
                "no_detection",
                "inconsistent_metadata",
            ],
        )

    def test_cross_split_filter_only_blocks_training(self):
        x = np.eye(4)[[0, 1, 1, 0, 2, 3]]
        tr = np.array([0, 1, 2, 4])
        mask = overlap_mask(x, np.zeros((len(x), 8), np.uint8), tr)
        self.assertEqual(tr[mask].tolist(), [0])

    def test_weights_and_pretraining(self):
        weights = sample_weights(np.array([12] + [39] * 20), np.array([0] + [1] * 20))
        self.assertAlmostEqual(weights.mean(), 1.0)
        self.assertGreater(weights[0], weights[1])
        data = np.array([[1.0, 1.0], [2.0, 3.0]])
        alt = data.copy()
        alt[0, 1] = 2
        _, std, metric = pretrain(data, alt)
        np.testing.assert_allclose(metric[0], 0)
        self.assertAlmostEqual(metric[1, 1], np.mean(((data - alt)[:, 1] / std[1]) ** 2))


@unittest.skipUnless((MODELS / "project_g_portrait.npz").is_file(), "run build_portrait.sh first")
class PortraitChecks(unittest.TestCase):
    def test_cache_integrity(self):
        with np.load(DATA / "portraits.npz") as f, np.load(DATA / "curated.npz") as curated:
            tr, _, _, test = partitions(f["ids"])
            rows = curated["rows"]
            self.assertEqual(len(rows), len(np.unique(rows)))
            self.assertTrue(np.isin(rows, tr).all())
            self.assertFalse(np.isin(rows, test).any())
            np.testing.assert_array_equal(curated["hashes"], f["hashes"][rows])
            self.assertEqual(len(f["flip_v"]), len(tr))
            self.assertEqual(len(f["flip_z"]), len(tr))
            self.assertTrue((curated["weights"] > 0).all())
            self.assertEqual(
                len(rows), json.loads((REPORTS / "curation.json").read_text())["decisions"]["keep"]
            )

    def test_same_identity_output(self):
        crop = cv2.resize(decode(next(images())[2]), (112, 112))
        v, z = PortraitEncoder().encode(crop)
        self.assertEqual(len(z), sum(TAPS.values()))
        blob = cv2.dnn.blobFromImage(crop, 1 / 127.5, mean=(127.5,) * 3, swapRB=True)
        expected = Net("w600k_mbf.onnx").run(blob)[0][0]
        np.testing.assert_allclose(v, expected, atol=1e-4)
        h = PortraitHeads()
        self.assertAlmostEqual(h.estimate(v, z), h.estimate(v[None], z[None])[0], places=4)

    def test_portrait_gallery(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "gallery.npz"
            pipe = Pipeline(path, portrait=True)
            self.assertEqual(pipe.analyze(np.zeros((320, 320, 3), np.uint8)), [])
            img = decode(next(images())[2])
            local = Path(tmp) / "one.png"
            cv2.imwrite(str(local), img)
            pipe.enroll("Sample", [local])
            self.assertEqual(Pipeline(path, portrait=True).analyze(img)[0]["name"], "Sample")
            save_db(path, "old", {})
            with self.assertRaises(ValueError):
                Pipeline(path, portrait=True)
            with self.assertRaises(ValueError):
                Pipeline(path, portrait=True, crowd=True)


if __name__ == "__main__":
    unittest.main()
