"""Protocol edge cases and equivalence of cached and live gallery scoring."""

import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np

from app import load_db, save_db
from engine import unit

from .assets import LOCAL
from .cascade import CascadeHeads, joint_template
from .collect import priors
from .face_cache import pairs
from .identity import best_threshold, gallery_cases, uncertain
from .pyramid import vote
from .wider_ap import annotations, evaluate, flags


class ProtocolTests(unittest.TestCase):
    def test_retina_anchors(self):
        p = priors(640)
        self.assertEqual(p.shape, (16800, 4))
        np.testing.assert_array_equal(
            p[[0, 1, 12800, 12801, 16000, 16001], 2], [16, 32, 64, 128, 256, 512]
        )
        np.testing.assert_array_equal(p[[0, 12800, 16000], 0], [4, 8, 16])

    def test_duplicates_and_ignored(self):
        truth = np.array([[0, 0, 10, 10], [40, 40, 12, 12]])
        labels = np.array([[True, True, True], [False, False, True]])
        pred = np.array([[0, 0, 10, 10], [40, 40, 12, 12], [0, 0, 10, 10], [9, 9, 6, 6]])
        counted, hits = flags(pred, truth, labels)
        np.testing.assert_array_equal(counted.sum(0), [3, 3, 4])
        np.testing.assert_array_equal(hits.sum(0), [1, 1, 2])
        self.assertFalse(hits[2].any())

    def test_threshold_grid(self):
        # Score ranks after normalization are 1, .5 and 0. The middle box is false.
        truth = np.array([[0, 0, 10, 10], [40, 40, 12, 12]])
        fake = {"img": (truth, np.ones((2, 3), bool))}
        with patch("experiments.frontier.wider_ap.annotations", return_value=fake):
            a = np.array([[0, 0, 10, 10, 0.9], [90, 90, 9, 9, 0.5], [40, 40, 12, 12, 0.1]])
            scores = evaluate({"img": a})
            self.assertAlmostEqual(scores["hard"], 5 / 6)
            with self.assertRaises(ValueError):
                evaluate({"img": a[::-1]})
            with self.assertRaises(ValueError):
                evaluate({})

    def test_pair_boundary(self):
        score = np.array([-0.1, 0.31, 0.31, 0.99])
        y = np.array([False, False, True, True])
        t = best_threshold(score, y)
        self.assertEqual(int(((score >= t) == y).sum()), 3)
        self.assertEqual(
            uncertain([[0.451, 0.2], [0.451, 0.4], [0.449, 0.1]]).tolist(), [False, True, True]
        )

    def test_consensus(self):
        x = np.array([[10, 10, 8, 9, 0.74], [90, 90, 5, 5, 0.6]], "f")
        y = np.array([[11, 10, 8, 9, 0.72]], "f")
        result = vote([x, y])
        self.assertEqual(len(result), 2)
        self.assertTrue(10 < result[0, 0] < 11)
        self.assertGreater(result[0, 4], 0.74)
        self.assertAlmostEqual(result[1, 4], 0.6)
        self.assertEqual(vote([x[:0], y[:0]]).shape, (0, 5))


@unittest.skipUnless((LOCAL / "age_r100.npz").is_file(), "requires local benchmark assets")
class DataTests(unittest.TestCase):
    def test_protocol_counts(self):
        gt = annotations()
        self.assertEqual(len(gt), 3226)
        self.assertEqual(sum(m[:, 2].sum() for _, m in gt.values()), 31958)
        rows = pairs()
        self.assertEqual(len(rows), 6000)
        for i in range(10):
            self.assertEqual(sum(int(s) for _, _, s, j in rows if j == i), 300)

    def test_gallery_equivalence(self):
        _ids, cases, scores = gallery_cases()
        e, q, _ = cases[1]
        heads = CascadeHeads()
        with np.load(LOCAL / "age_aligned.npz") as f, np.load(LOCAL / "age_r100.npz") as big:
            idx = f["ix"]
            a = f["flip"]
            b = unit(big["raw"])
        enrolled = np.searchsorted(idx, e)
        templates = np.stack(
            [joint_template(np.column_stack([heads.descriptor(a[rows]), b[rows]])) for rows in enrolled]
        )
        for j in range(len(q)):
            i = np.searchsorted(idx, q[j])
            with patch.object(heads, "strong", return_value=b[i]) as fn:
                out, used = heads.rank(a[i], None, None, templates)
                self.assertEqual(fn.called, used)
                np.testing.assert_allclose(out, scores["cascade_single"][1][j], atol=2e-6)
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / "db.npz"
            save_db(p, heads.version, {"x": templates[0]}, heads.width)
            self.assertEqual(load_db(p, heads.version)["x"].shape, (1025,))
            with self.assertRaises(ValueError):
                load_db(p, "other")
            save_db(p, heads.version, {}, heads.width)
            self.assertEqual(load_db(p, heads.version), {})


if __name__ == "__main__":
    unittest.main()
