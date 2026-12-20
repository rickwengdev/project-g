"""Independent numerical checks of the published main cohort. No reserve files are opened."""

import csv
import json
from collections import defaultdict
from hashlib import sha256
from pathlib import Path
from unittest import TestCase
from unittest.mock import patch
from xml.etree.ElementTree import fromstring
from zipfile import ZipFile

import cv2
import numpy as np
from PIL import Image

from . import assets
from . import panels as p
from .near import HISTORY, META, Guard


class Invariants(TestCase):
    def test_lock(self):
        self.assertEqual(
            assets.sha(p.LOCK),
            "d5c6ec06ccb2f2f308f5841b2c82b1cf5a16e438066f6af3bbf8cb3646cc429b",
        )
        summary = json.loads(p.LOCK.read_text())
        self.assertEqual(summary["seed"], 24122027)
        self.assertEqual(summary["purpose"], "main")
        self.assertEqual(summary["history"], assets.sha(META))
        self.assertEqual(summary["prior_files"], 73310)
        self.assertEqual(
            json.loads(META.read_text())["archive_sha256"], assets.sha(HISTORY)
        )
        self.assertEqual(summary["prior_lock"], assets.sha(p.old.LOCK))
        self.assertEqual(summary["dark_face_sha256"], assets.DARK_SHA)
        self.assertEqual(summary["oid_v5_sha256"], assets.CSV_SHA)
        self.assertEqual(summary["mask_sha256"], p.old.MASK_SHA)
        self.assertEqual(set(summary["panels"]), set(p.SPLITS))
        self.assertEqual(sum(p.N_MAIN.values()), 2816)
        self.assertEqual(sum(s["faces"] for s in summary["panels"].values()), 8116)
        self.assertEqual(sum(s["empty"] for s in summary["panels"].values()), 763)
        with self.assertRaises(FileExistsError):
            p.prepare()

    def test_main_only_and_tampering(self):
        for bad in (
            "reserve",
            "main",
            "reserve/oi",
            "../reserve/fddb",
            "other",
            "test",
            "",
        ):
            with self.assertRaises(ValueError):
                p.table(bad)
            with self.assertRaises(ValueError):
                p.ground_truth(bad)
            with self.assertRaises(ValueError):
                next(p.images(bad))
        with (
            patch.object(p, "sha", return_value="tampered"),
            self.assertRaises(ValueError),
        ):
            p.table("ufdd")

    def test_identity_and_geometry(self):
        with np.load(HISTORY, allow_pickle=False) as f:
            prev_files = set(f["sha"].astype("U64"))
            prev_pixels = set(f["pix"].astype("U64"))
        self.assertEqual(len(prev_files), 73310)
        self.assertEqual(len(prev_pixels), 73310)
        for domain, n in p.N_MAIN.items():
            manifest = p.table(domain)
            self.assertEqual(len(manifest), n)
            self.assertEqual(list(manifest), assets.order(manifest))
            gt = p.ground_truth(domain)
            for k, x in p.images(domain):
                r = manifest[k]
                self.assertEqual(r["wh"], [x.shape[1], x.shape[0]])
                self.assertEqual(sha256(x).hexdigest(), r["pixel_sha256"])
                self.assertNotIn(r["sha256"], prev_files)
                self.assertNotIn(r["pixel_sha256"], prev_pixels)
                prev_files.add(r["sha256"])
                prev_pixels.add(r["pixel_sha256"])
                b, v = gt[k]
                self.assertEqual(b.dtype, np.dtype("d"))
                self.assertEqual(v.dtype, np.dtype(bool))
                self.assertEqual(b.shape, (len(v), 4))
                self.assertTrue(np.isfinite(b).all())
                self.assertTrue((b[v, 2:] > 0).all())
                self.assertTrue((b[v, :2] < r["wh"]).all())
                self.assertTrue((b[v, :2] + b[v, 2:] > 0).all())
        self.assertEqual(len(prev_files), 73310 + 2816)
        self.assertEqual(len(prev_pixels), 73310 + 2816)

    def test_ufdd(self):
        prev = set(p.old.table("ufdd"))
        for slug in p.old.UF_HISTORY:
            prev.update(json.loads((p.old.DATA / slug).read_text()))
        # Check fit/dev IDs from a separately frozen inventory instead of reconstructing their split.
        hist = json.loads((p.old.DATA / "colab/inputs.json").read_text())["records"]
        for d in ("ufdd_fit", "ufdd_dev"):
            prev.update(Path(row[0]).name for row in hist[d])
        self.assertEqual(len(prev), 5492)
        new = p.table("ufdd")
        self.assertFalse(set(new) & prev)
        with ZipFile(p.UFDD.parent / "annotations.zip") as z:
            original = json.loads(z.read("annotations/ufdd_train.json"))
        ids = {r["id"]: Path(r["file_name"]).name for r in original["images"]}
        indexed = defaultdict(list)
        for r in original["annotations"]:
            indexed[ids[r["image_id"]]].append(r)
        for k, item in new.items():
            expected = (
                np.asarray([o["bbox"] for o in indexed[k]], "d").reshape(-1, 4) * 384.0
            )
            np.testing.assert_allclose(
                np.asarray(item["boxes"]).reshape(-1, 4), expected
            )
            self.assertEqual(item["wh"], [384, 384])

    def test_oi(self):
        older = set(p.old.table("oi"))
        for key in p.old.OI_HISTORY:
            older.update(json.loads((p.old.DATA / key).read_text()))
        self.assertEqual(len(older), 5040)
        new = p.table("oi")
        self.assertFalse(set(new) & older)
        labels = {}
        boxes = defaultdict(list)
        with (assets.ROOT / assets.LABELS).open() as f:
            for r in csv.DictReader(f):
                k = r["ImageID"]
                if (
                    k in new
                    and r["Source"] == "verification"
                    and r["LabelName"] == "/m/0dzct"
                ):
                    labels[k] = int(r["Confidence"])
        with (assets.ROOT / assets.BOXES).open() as f:
            for r in csv.DictReader(f):
                k = r["ImageID"]
                if k not in new or r["LabelName"] != "/m/0dzct":
                    continue
                self.assertTrue(
                    all(r[s] == "0" for s in ("IsGroupOf", "IsInside", "IsDepiction"))
                )
                self.assertEqual(r["Confidence"], "1")
                w, h = new[k]["wh"]
                x, y, a, b = [float(r[s]) for s in ("XMin", "YMin", "XMax", "YMax")]
                boxes[k].append([x * w, y * h, a * w, b * h])
        self.assertEqual(len(labels), 1024)
        self.assertEqual(sum(labels.values()), 512)
        for k, item in new.items():
            self.assertEqual(item["verified"], labels[k])
            self.assertEqual(bool(boxes[k]), bool(labels[k]))
            with Image.open(p.PRIMARY / "frames" / item["sha256"]) as im:
                self.assertEqual(im.getexif().get(274, 1), 1)
            b = np.array(item["boxes"], "d").reshape(-1, 4)
            np.testing.assert_allclose(
                np.column_stack([b[:, :2], b[:, :2] + b[:, 2:]]),
                np.asarray(boxes[k]).reshape(-1, 4),
                atol=1.0e-7,
                rtol=0,
            )

    def test_fddb(self):
        new = p.table("fddb")
        for slug in p.old.FD_HISTORY:
            self.assertFalse(
                set(json.loads((p.old.DATA / slug).read_text())) & set(new)
            )
        self.assertFalse(set(p.old.table("fddb")) & set(new))
        raw = p.novel.ellipses()
        angle = np.arange(8192) * np.pi / 4096
        for k, item in new.items():
            for row, rect in zip(raw[k], item["boxes"], strict=True):
                a, b, t, x, y, _ = row
                c, s = np.cos(t), np.sin(t)
                u = x + a * c * np.cos(angle) - b * s * np.sin(angle)
                v = y + a * s * np.cos(angle) + b * c * np.sin(angle)
                np.testing.assert_allclose(
                    rect, [u.min(), v.min(), np.ptp(u), np.ptp(v)], atol=0.0005, rtol=0
                )

    def test_masks(self):
        new = p.table("mask")
        self.assertFalse(set(new) & set(p.old.table("extra")))
        with ZipFile(p.old.MASK) as z:
            for k, item in new.items():
                labels = fromstring(z.read(f"annotations/{k}.xml")).findall("object")
                w, h = item["wh"]
                self.assertEqual(len(labels), len(item["boxes"]))
                for source, box, cat in zip(
                    labels, item["boxes"], item["classes"], strict=True
                ):
                    self.assertEqual(source.findtext("name"), cat)
                    self.assertIn(
                        cat, ["with_mask", "without_mask", "mask_weared_incorrect"]
                    )
                    x, y, a, b = [
                        int(source.findtext("bndbox/" + s))
                        for s in ("xmin", "ymin", "xmax", "ymax")
                    ]
                    self.assertEqual(box, [x - 1, y - 1, min(a, w) - x, min(b, h) - y])

    def test_dark(self):
        new = p.table("dark")
        self.assertEqual(assets.sha(assets.DARK), assets.DARK_SHA)
        with ZipFile(assets.DARK) as z:
            for k, item in new.items():
                lines = (
                    z.read("dark_face/label/" + k + ".txt")
                    .decode()
                    .strip()
                    .splitlines()
                )
                self.assertEqual(int(lines[0]), len(item["boxes"]))
                self.assertEqual(item["wh"], [1080, 720])
                self.assertEqual(
                    sha256(z.read("dark_face/image/" + k + ".png")).hexdigest(),
                    item["sha256"],
                )
                for rect, line in zip(item["boxes"], lines[1:], strict=True):
                    x, y, w, h = rect
                    self.assertEqual([x, y, x + w, y + h], list(map(int, line.split())))

    def test_guard_on_synthetic_data(self):
        y, x = np.indices((256, 480))
        u = (
            (np.sin(x / 35) + 1) * 60
            + 50
            + (np.sin(y / 32) + 1) * 30
            + np.where((x - 140) ** 2 + (y - 105) ** 2 < 2700, 40, 0)
        ).astype("u1")
        img = np.stack([u, u[:, ::-1], u], axis=2)
        g = Guard(capacity=4)
        g.size = 0
        g.initial = 0

        def enc(a, fmt, opt=None):
            ok, b = cv2.imencode(fmt, a, [] if opt is None else opt)
            self.assertTrue(ok)
            return b.tobytes()

        png = enc(img, ".png")
        one, _ = g.check(png)
        self.assertIsNone(one)
        self.assertEqual(g.check(png)[0], "file")
        self.assertEqual(
            g.check(enc(img, ".png", [cv2.IMWRITE_PNG_COMPRESSION, 8]))[0], "pixel"
        )
        self.assertEqual(g.check(enc(img[:, ::-1], ".jpg"))[0], "near_selected_flip")
        self.assertEqual(
            g.check(enc(cv2.resize(img, (240, 128)), ".jpg"))[0], "near_selected"
        )
        self.assertEqual(g.size, 1)
