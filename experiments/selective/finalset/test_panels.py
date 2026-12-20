"""Synthetic-only tests. No real evaluation data or gates are touched."""

import tempfile
import unittest
from dataclasses import replace
from pathlib import Path
from unittest.mock import patch

import cv2
import numpy as np

from . import panels as p


class TestGates(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        root = Path(temp.name)
        folder = root / "primary"
        (folder / "frames").mkdir(parents=True)
        sizes = patch.object(p, "N_PRIMARY", dict.fromkeys(p.SPLITS, 2))
        sizes.start()
        self.addCleanup(sizes.stop)
        specs = {}
        roster = []
        for j, s in enumerate(p.SPLITS):
            rows = {}
            for i in range(2):
                name = str(2 - i)
                im = np.full((25, 34, 3), j * 4 + i, dtype=np.uint8)
                ok, buffer = cv2.imencode(".png", im)
                self.assertTrue(ok)
                h, pix = p._digest(buffer), p._digest(im)
                scene = p._digest(f"{s}/{0 if s == 'mmd' else i}".encode())
                (folder / "frames" / h).write_bytes(buffer)
                rec = {
                    "wh": [34, 25],
                    "sha256": h,
                    "pixel_sha256": pix,
                    "scene": scene,
                    "boxes": [[1, 2, 15, 17]],
                    "valid": [True],
                }
                if s == "afw" and i == 1:
                    rec["valid"] = [False]
                if s == "oi":
                    rec["verified"] = i
                    if not i:
                        rec["boxes"] = []
                        rec["valid"] = []
                if s == "mmd":
                    rec["classes"] = ["face_no_mask"]
                    rec["quality"] = {
                        "strict": i == 1,
                        "face_consistency": [i == 1],
                        "annotation_flags": {"border": 1 - i},
                    }
                rows[name] = rec
                roster.append((p._digest(p._encode([s, name])), h, pix, scene))
            raw = p._encode(rows)
            (folder / (s + ".json")).write_bytes(raw)
            specs[s] = {
                "images": 2,
                "sha256": p._digest(raw),
                "faces": sum(sum(r["valid"]) for r in rows.values()),
                "ignored": int(s == "afw"),
                "empty": int(s == "oi"),
            }
        rost = p._digest(p._encode(sorted(roster)))
        audit = {
            "seed": p.SEED,
            "schema": "finalset.1",
            "roster_sha256": {"primary": rost},
            "references": {"total_files": 77550},
            "shared_files": 0,
            "shared_ids": 0,
            "shared_pixels": 0,
            "shared_scenes": 0,
        }
        ab = p._encode(audit)
        (root / "audit.json").write_bytes(ab)
        meta = {
            "purpose": "primary",
            "seed": p.SEED,
            "schema": "finalset.1",
            "roster_sha256": rost,
            "audit_sha256": p._digest(ab),
            "panels": specs,
        }
        lock = root / "lock.json"
        lock.write_bytes(p._encode(meta))
        self.q = p.Reader(
            "primary", p._digest(lock.read_bytes()), lock, root / "freeze.json", folder
        )

    def allow(self, stage="primary", digest=None):
        self.q.GATE.write_bytes(
            p._encode(
                {
                    "stage": stage,
                    "finalset": digest or self.q.EXPECTED,
                    "extra": "ignored",
                }
            )
        )

    def test_missing_gate_before_metadata_and_pixels(self):
        absent = replace(self.q, LOCK=self.q.LOCK.parent / "nonexistent")
        for call in (
            lambda: absent.verify(),
            lambda: absent.ground_truth("mmd"),
            lambda: next(absent.images("oi")),
        ):
            with self.assertRaisesRegex(RuntimeError, "separate"):
                call()

    def test_wrong_stage(self):
        self.allow("confirm")
        with self.assertRaisesRegex(ValueError, "gate"):
            self.q.verify(False)
        self.allow(digest="ff" * 32)
        with self.assertRaisesRegex(ValueError, "gate"):
            self.q.table("oi")

    def test_other_gate_never_opens(self):
        self.allow()
        confirm = replace(
            self.q, stage="confirm", GATE=self.q.LOCK.parent / "confirm_freeze.json"
        )
        with self.assertRaises(RuntimeError):
            confirm.table("pascal")
        with self.assertRaises(ValueError):
            self.q.table("../confirm/afw")

    def test_verified_roster_and_original_colors(self):
        self.allow()
        self.assertEqual(self.q.verify()["purpose"], "primary")
        imgs = dict(self.q.images("mmd"))
        self.assertEqual(imgs["1"].dtype, np.uint8)
        self.assertEqual(imgs["1"].shape, (25, 34, 3))
        self.assertTrue(np.all(imgs["1"] == 9))

    def test_oi_empty_and_held_ignore(self):
        self.allow()
        box, valid = self.q.ground_truth("oi")["2"]
        self.assertEqual(box.shape, (0, 4))
        self.assertEqual(box.dtype, np.float64)
        self.assertEqual(valid.dtype, np.bool_)
        self.assertEqual(valid.shape, (0,))
        self.assertEqual(self.q.ground_truth("afw")["1"][1].tolist(), [False])

    def test_sensitivity_preserves_primary(self):
        self.allow()
        self.assertEqual(self.q.sensitivity_ids("mmd"), {"1"})
        self.assertEqual(set(self.q.ground_truth("mmd")), {"1", "2"})
        self.assertEqual(self.q.sensitivity_ids("pascal"), {"1", "2"})
        self.assertEqual(self.q.scene_ids("mmd").tolist(), [0, 0])
        self.assertEqual(set(self.q.scene_ids("oi")), {0, 1})

    def test_audit_corruption(self):
        self.allow()
        (self.q.LOCK.parent / "audit.json").write_text("{}")
        with self.assertRaisesRegex(ValueError, "digest"):
            self.q.ground_truth("oi")

    def test_manifest_corruption(self):
        self.allow()
        (self.q.folder / "afw.json").write_text("{}")
        with self.assertRaisesRegex(ValueError, "digest"):
            self.q.verify(False)

    def test_image_corruption(self):
        self.allow()
        row = self.q.table("pascal")["1"]
        (self.q.folder / "frames" / row["sha256"]).write_bytes(b"bad")
        self.q.verify(False)
        with self.assertRaisesRegex(ValueError, "image digest"):
            self.q.verify(True)

    def test_invalid_pixels_and_shapes(self):
        self.allow()
        row = self.q.table("oi")["1"]
        bad = dict(row, pixel_sha256="0" * 64)
        with self.assertRaisesRegex(ValueError, "pixels"):
            p._decode(self.q.folder / "frames" / row["sha256"], bad)
        for patch_ in (
            {"boxes": [[2.0, 4.0, -1.0, 12.0]]},
            {"valid": [1]},
            {"verified": 0},
            {"wh": [4, 8]},
        ):
            with self.assertRaises(ValueError):
                p._label_check("oi", dict(row, **patch_))

    def test_gate_rechecks_on_access(self):
        self.allow()
        self.q.verify(False)
        self.allow("confirm")
        with self.assertRaises(ValueError):
            self.q.table("afw")
