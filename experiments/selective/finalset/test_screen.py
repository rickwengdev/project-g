"""Small artificial examples for deduplication, annotation and grouping."""

import unittest

import numpy as np

from . import catalog as c
from . import local, quality, screen


class TestVisualScreen(unittest.TestCase):
    def setUp(self):
        self.rng = np.random.default_rng(117)
        self.r = self.rng.integers(0, 255, (3, 32, 32), dtype="u1")

    def test_mirror_crop_and_unrelated(self):
        fresh = self.rng.integers(0, 255, (32, 32), dtype="u1")
        a = np.stack([self.r[0, :, ::-1], screen.crops(self.r)[1], fresh])
        z = np.zeros(3, bool)
        self.assertEqual(screen.relative(a, self.r, z, z, True), {0, 1})

    def test_reciprocal_crop(self):
        z = np.zeros(3, bool)
        b = screen.crops(self.r)
        self.assertEqual(screen.relative(self.r, b, z, z, True), {0, 1, 2})

    def test_transitive_contamination(self):
        rows = [("mmd", {"id": str(i)}) for i in range(6)]
        reasons = {0: "prior_visual"}
        selected = screen.choose(rows, reasons, {(0, 2), (1, 2), (3, 4)})
        self.assertEqual(len(selected), 2)
        self.assertTrue({0, 1, 2}.isdisjoint(selected))
        self.assertIn(5, selected)
        self.assertEqual(reasons[1], "transitive_prior")

    def test_scene_never_split(self):
        rows = [("oi", {"id": str(i), "verified": int(i % 2)}) for i in range(40)]
        grouping = {i: i for i in range(40)}
        grouping[4] = grouping[3]
        roles, scenes = screen.partition(rows, list(range(40)), grouping)
        self.assertEqual([len(r["oi"]) for r in roles], [28, 12])
        self.assertEqual(set(roles[0]["oi"]) | set(roles[1]["oi"]), set(range(40)))
        self.assertFalse(
            {scenes[i] for i in roles[0]["oi"]} & {scenes[i] for i in roles[1]["oi"]}
        )
        reordered = screen.partition(rows, list(reversed(range(40))), grouping)[0]
        self.assertEqual(set(reordered[0]["oi"]), set(roles[0]["oi"]))

    def test_file_or_pixel_equivalence(self):
        rows = [
            ("mmd", {"id": "a", "sha256": "x", "pixel_sha256": "p"}),
            ("mmd", {"id": "b", "sha256": "w", "pixel_sha256": "q"}),
            ("oi", {"id": "c", "sha256": "s", "pixel_sha256": "q"}),
        ]
        why, edges = screen.exact(rows, [("y", "p")], set())
        self.assertEqual(why, {0: "prior_pixels"})
        self.assertEqual(edges, {(1, 2)})

    def test_local_geometric_consensus(self):
        xy = self.rng.uniform(20, 460, (45, 2)).astype("f")
        d = self.rng.integers(0, 255, (45, 32), dtype="u1")
        self.assertEqual(local.match(xy, d, [500, 500], xy + 12, d, [520, 520]), 2)
        self.assertEqual(local.match(xy, d, [500, 500], xy[::-1], d, [520, 520]), 0)
        self.assertEqual(
            local.shortlist(np.concatenate([d, d]), np.array([0, 45, 90])), [(0, 1)]
        )

    def test_temporal_rule(self):
        self.assertEqual(c.nearest([10, 90], 87), 3)
        self.assertEqual(c.nearest([10, 90], -1), 11)
        self.assertEqual(c.nearest([10, 90], 99), 9)


class TestLabels(unittest.TestCase):
    def test_matlab_endpoints(self):
        b = c.box_xywh([[1, 2, 100, 80]], matlab=True)
        np.testing.assert_array_equal(b, [[0, 1, 99, 78]])
        np.testing.assert_array_equal(c.box_xywh([[0, 1, 100, 80]]), [[0, 1, 100, 79]])
        self.assertTrue(c.valid_geometry(b, (99, 79)))
        self.assertFalse(c.valid_geometry(b, (98, 79)))

    def test_duplicate_and_orphan(self):
        b = np.array([[5, 5, 30, 32]])
        self.assertEqual(c.mmd_check(np.vstack([b, b]), []), "overlapping_face_labels")
        self.assertEqual(
            c.mmd_check(b, [("eyeglasses", [50, 40, 60, 50])]), "orphan_accessory"
        )
        self.assertIsNone(c.mmd_check(b, [("eyeglasses", [7, 7, 14, 20])]))

    def test_no_invented_boxes(self):
        r = {
            "boxes": [[10, 12, 25, 25]],
            "classes": ["face_with_mask"],
            "wh": [100, 100],
        }
        ann = {
            "Annotations": [
                {"classname": "face_with_mask", "BoundingBox": [10, 12, 35, 37]}
            ]
        }
        self.assertFalse(quality.mmd(r, ann)["strict"])
        ann["Annotations"].append(
            {"classname": "mask_surgical", "BoundingBox": [12, 20, 29, 33]}
        )
        self.assertTrue(quality.mmd(r, ann)["strict"])
        ann["Annotations"].append({"classname": "hat", "BoundingBox": [72, 70, 95, 76]})
        q = quality.mmd(r, ann)
        self.assertEqual(q["annotation_flags"]["unlinked_accessory"], 1)
        self.assertFalse(q["strict"])
        self.assertEqual(r["boxes"], [[10, 12, 25, 25]])

    def test_annotation_mismatch(self):
        r = {
            "boxes": [[10, 12, 25, 25]],
            "classes": ["face_with_mask"],
            "wh": [100, 100],
        }
        ann = {
            "Annotations": [
                {"classname": "face_with_mask", "BoundingBox": [10, 12, 25, 37]}
            ]
        }
        with self.assertRaises(ValueError):
            quality.mmd(r, ann)
