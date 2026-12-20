"""Validate manifests, ID history and annotations without reading any model output."""

import hashlib
import json
from pathlib import Path
from unittest import TestCase
from xml.etree.ElementTree import fromstring
from zipfile import ZipFile

import numpy as np
from PIL import Image

from . import panels as p


def known_ids(manifests):
    return {k for name in manifests for k in json.loads((p.DATA / name).read_text())}


class CohortAudit(TestCase):
    def test_lock_and_history(self):
        lock = json.loads(p.LOCK.read_text())
        self.assertEqual(lock["seed"], 813410)
        self.assertEqual(lock["prior_unique_sha256"], 72286)
        self.assertEqual(lock["exact_file_overlap"], 0)
        for key, h in lock["previous_manifest_sha256"].items():
            self.assertEqual(p.digest(p.DATA / key), h)
        self.assertFalse(set(p.table("oi")) & known_ids(p.OI_HISTORY))
        self.assertFalse(set(p.table("fddb")) & known_ids(p.FD_HISTORY))
        old_uf = known_ids(p.UF_HISTORY)
        # Independent cross-check with the pre-existing public training image inventory.
        src = json.loads((p.DATA / "colab/inputs.json").read_text())["records"]
        for group in ["ufdd_fit", "ufdd_dev"]:
            old_uf.update(Path(entry[0]).name for entry in src[group])
        self.assertEqual(len(old_uf), 5236)
        self.assertFalse(set(p.table("ufdd")) & old_uf)
        with self.assertRaises(ValueError):
            p.table("dev")
        with self.assertRaises(FileExistsError):
            p.prepare()

    def test_image_hashes_and_boxes(self):
        content = set()
        pixels = set()
        lock = json.loads(p.LOCK.read_text())
        for group in p.SPLITS:
            gt = p.ground_truth(group)
            items = p.table(group)
            self.assertEqual(len(gt), 256)
            self.assertEqual(
                sum(int(v.sum()) for _, v in gt.values()),
                lock["panels"][group]["faces"],
            )
            self.assertEqual(
                sum(not len(b) for b, _ in gt.values()), lock["panels"][group]["empty"]
            )
            missing = set(gt)
            for k, img in p.images(group):
                missing.remove(k)
                self.assertEqual(img.dtype, np.uint8)
                self.assertEqual(img.shape[2], 3)
                h, w = img.shape[:2]
                self.assertEqual(items[k]["wh"], [w, h])
                content.add(items[k]["sha256"])
                pixels.add((h, w, hashlib.sha256(img.tobytes()).digest()))
                b, v = gt[k]
                self.assertEqual(b.shape, (len(v), 4))
                self.assertEqual(v.dtype, bool)
                self.assertEqual(b.dtype, np.float64)
                self.assertTrue(np.isfinite(b).all())
                self.assertTrue((b[v, 2:] > 0).all())
                self.assertTrue((b[v, :2] + b[v, 2:] > 0).all())
                self.assertTrue((b[v, :2] < [w, h]).all())
            self.assertFalse(missing)
        self.assertEqual(len(content), 1024)
        self.assertEqual(len(pixels), 1024)

    def test_oi(self):
        gt = p.ground_truth("oi")
        groups = p.eligible()
        self.assertEqual(list(map(len, groups)), [233, 224])
        for c in [0, 1]:
            ids = {k for k, (b, _) in gt.items() if bool(len(b)) == bool(c)}
            self.assertEqual(ids, set(groups[c][:128]))
        for row in p.table("oi").values():
            with Image.open(p.FRAMES / row["sha256"]) as im:
                self.assertEqual(im.getexif().get(274, 1), 1)

    def test_ufdd(self):
        with ZipFile(p.UFDD.parent / "annotations.zip") as z:
            data = json.loads(z.read("annotations/ufdd_train.json"))
        names = {Path(im["file_name"]).name: im["file_name"] for im in data["images"]}
        gt = p.ground_truth("ufdd")
        with ZipFile(p.UFDD) as z:
            for k, v in p.table("ufdd").items():
                self.assertEqual(
                    hashlib.sha256(z.read(names[k])).hexdigest(), v["sha256"]
                )
                self.assertEqual(v["wh"], [384, 384])
                self.assertTrue((gt[k][0][:, :2] + gt[k][0][:, 2:] <= 384.005).all())

    def test_fddb(self):
        ellipses = p.novel.ellipses()
        t = np.linspace(0, 2 * np.pi, 4096, endpoint=False)
        for k, (b, v) in p.ground_truth("fddb").items():
            self.assertTrue(v.all())
            for (ra, rb, r, x, y, _), box in zip(ellipses[k], b, strict=True):
                dx = ra * np.cos(t)
                dy = rb * np.sin(t)
                u = x + np.cos(r) * dx - np.sin(r) * dy
                z = y + np.cos(r) * dy + np.sin(r) * dx
                np.testing.assert_allclose(
                    box, [u.min(), z.min(), np.ptp(u), np.ptp(z)], atol=0.001, rtol=0
                )

    def test_make_ml(self):
        self.assertEqual(p.digest(p.MASK), p.MASK_SHA)
        gt = p.ground_truth("extra")
        with ZipFile(p.MASK) as z:
            for k, (b, v) in gt.items():
                self.assertTrue(v.all())
                label = fromstring(z.read(f"annotations/{k}.xml"))
                w, h = [int(label.findtext("size/" + s)) for s in ("width", "height")]
                self.assertEqual(int(label.findtext("size/depth")), 3)
                for item, box in zip(label.findall("object"), b, strict=True):
                    xmin, ymin, xmax, ymax = [
                        int(item.findtext("bndbox/" + tag))
                        for tag in ("xmin", "ymin", "xmax", "ymax")
                    ]
                    start = box[:2] + 1
                    np.testing.assert_array_equal(start, [xmin, ymin])
                    np.testing.assert_array_equal(
                        start + box[2:], [min(w, xmax), min(h, ymax)]
                    )
