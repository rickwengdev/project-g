"""In-memory gate checks. Synthetic files only. No real reserve sources."""

import hashlib
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import patch

import cv2
import numpy as np

from . import panels as p


def dump(file, obj):
    data = json.dumps(obj).encode()
    file.write_bytes(data)
    return hashlib.sha256(data).hexdigest()


class HoldoutAPI(TestCase):
    def setUp(self):
        d = TemporaryDirectory()
        self.addCleanup(d.cleanup)
        root = Path(d.name)
        self.main = root / "main"
        self.hold = root / "reserve"
        self.main_meta = root / "a.json"
        self.reserve_meta = root / "b.json"
        self.gate = root / "study.json"
        n = {k: 2 for k in p.SPLITS}
        self.ctx = patch.multiple(
            p,
            DATA=root,
            PRIMARY=self.main,
            RESERVE=self.hold,
            MAIN_LOCK=self.main_meta,
            LOCK=self.reserve_meta,
            GATE=self.gate,
            N_RESERVE=n,
            N_MAIN=n,
            EXPECTED="stub",
            EXPECTED_MAIN="stub",
        )
        self.ctx.start()
        self.addCleanup(self.ctx.stop)
        p._check_inventory.cache_clear()
        self.addCleanup(p._check_inventory.cache_clear)
        for i, (folder, which) in enumerate(
            [(self.main, "main"), (self.hold, "reserve")]
        ):
            (folder / "frames").mkdir(parents=True)
            obj = {
                "purpose": which,
                "seed": 13,
                "history": "digest",
                "prior_lock": "old",
                "prior_files": 32,
                "near_guard": {},
                "panels": {},
            }
            for j, s in enumerate(p.SPLITS):
                rows = {}
                for b in range(2):
                    pixels = np.full((8, 12, 3), i * 20 + j * 2 + b, "uint8")
                    ok, img = cv2.imencode(".png", pixels)
                    self.assertTrue(ok)
                    h = hashlib.sha256(img.tobytes()).hexdigest()
                    rows[f"{which}_{b}"] = {
                        "sha256": h,
                        "pixel_sha256": hashlib.sha256(pixels).hexdigest(),
                        "wh": [12, 8],
                        "boxes": [[1, 1, 4, 5]] if b else [],
                        "valid": [True] if b else [],
                    }
                    # Never create a primary image: any primary image read must fail.
                    if folder == self.hold:
                        (folder / "frames" / h).write_bytes(img.tobytes())
                obj["panels"][s] = {
                    "images": 2,
                    "faces": 1,
                    "empty": 1,
                    "sha256": dump(folder / (s + ".json"), rows),
                }
            if i:
                p.EXPECTED = dump(self.reserve_meta, obj)
            else:
                p.EXPECTED_MAIN = dump(self.main_meta, obj)
        dump(self.gate, {"reserve": p.EXPECTED})

    def reseal(self, edit):
        path = self.hold / "oi.json"
        rows = json.loads(path.read_text())
        main = json.loads((self.main / "oi.json").read_text())
        edit(rows, main)
        obj = json.loads(self.reserve_meta.read_text())
        obj["panels"]["oi"]["sha256"] = dump(path, rows)
        p.EXPECTED = dump(self.reserve_meta, obj)
        dump(self.gate, {"reserve": p.EXPECTED})

    def test_valid_gate_and_no_primary_pixels(self):
        self.assertEqual(p.verify()["purpose"], "reserve")
        for s in p.SPLITS:
            gt = p.ground_truth(s)
            self.assertEqual(gt["reserve_0"][0].shape, (0, 4))
            self.assertEqual(gt["reserve_1"][1].dtype, np.dtype(bool))
            self.assertEqual(gt["reserve_1"][0].dtype, np.dtype("d"))
            self.assertEqual([k for k, _ in p.images(s)], ["reserve_0", "reserve_1"])

    def test_guard_before_any_metadata(self):
        self.gate.rename(self.gate.with_suffix(".off"))
        # No other file exists at this path. Correct ordering yields RuntimeError.
        with patch.object(p, "LOCK", self.gate.with_suffix(".missing")):
            with self.assertRaises(RuntimeError):
                p.table("ufdd")
            with self.assertRaises(RuntimeError):
                p.verify()
            with self.assertRaises(RuntimeError):
                next(p.images("ufdd"))
        dump(self.gate, {"reserve": p.EXPECTED_MAIN})
        with self.assertRaises(ValueError):
            p.ground_truth("ufdd")

    def test_digest_and_invalid_split(self):
        for name in ["../main/oi", "reserve/oi", "train", "test", "oi.json", ""]:
            with self.assertRaises(ValueError):
                p.table(name)
        p.table("oi")
        dump(self.hold / "oi.json", {})
        with self.assertRaises(ValueError):
            p.table("oi")

    def test_edited_pixels(self):
        name = p.table("oi")["reserve_1"]["sha256"]
        (self.hold / "frames" / name).write_bytes(b"not corresponding to checksum")
        self.assertEqual(p.verify(False)["purpose"], "reserve")
        with self.assertRaises(ValueError):
            p.verify()

    def test_disjoint_id(self):
        def edit(x, y):
            x["main_0"] = x.pop("reserve_0")

        self.reseal(edit)
        with self.assertRaises(ValueError):
            p.verify(False)

    def test_disjoint_bytes(self):
        self.reseal(lambda x, y: x["reserve_1"].update(sha256=y["main_1"]["sha256"]))
        with self.assertRaises(ValueError):
            p.verify(False)

    def test_disjoint_decoded(self):
        self.reseal(
            lambda x, y: x["reserve_1"].update(pixel_sha256=y["main_1"]["pixel_sha256"])
        )
        with self.assertRaises(ValueError):
            p.verify(False)

    def test_invalid_boxes(self):
        self.reseal(lambda x, _: x["reserve_1"].update(boxes=[[0, 0, -1, 2]]))
        with self.assertRaises(ValueError):
            p.verify(False)
