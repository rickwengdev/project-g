"""Fixture coverage for the stream adapter; no train/val records required."""

import io
import json
import unittest
from zipfile import ZipFile

import numpy as np

from . import reader


def sample(a=23, alias=42, category=1):
    return {
        "categories": [{"id": category, "name": "bird"}],
        "images": [
            {"id": alias, "file_name": f"{a:012}.jpg", "width": 40, "height": 30},
            {
                "id": alias + 1,
                "file_name": f"{a + 1:012}.jpg",
                "width": 20,
                "height": 10,
            },
        ],
        "annotations": [
            {"image_id": alias, "bbox": [1, 2, 3, 4], "category_id": category},
            {"image_id": alias, "bbox": [9, 10, 1, 1], "category_id": category},
            {"image_id": alias, "bbox": [9, 10, 0, 1], "category_id": category},
            {
                "image_id": alias + 1,
                "bbox": [1, 2, 3, 4],
                "category_id": category,
                "iscrowd": 1,
            },
        ],
    }


def parse(rows):
    data = io.BytesIO()
    with ZipFile(data, "w") as z:
        for n, item in enumerate(rows):
            z.writestr(f"train{n}.json", json.dumps(item))
        z.writestr("__MACOSX/._train.json", "invalid")
    with ZipFile(data) as z:
        return reader.arrays(z, reader.members(z, "sama"), {1: "bird"})


class ReaderTest(unittest.TestCase):
    def test_empty_frames_and_local_ids(self):
        q, n = parse([sample(), sample(5)])
        self.assertEqual(
            n,
            {
                "members": 2,
                "images": 4,
                "total": 8,
                "valid": 4,
                "nonpositive_noncrowd": 2,
                "crowd": 2,
                "empty_after_filter": 2,
            },
        )
        np.testing.assert_array_equal(q["ids"], [5, 6, 23, 24])
        np.testing.assert_array_equal(q["ptr"], [0, 2, 2, 4, 4])
        np.testing.assert_array_equal(q["boxes"][0], [1, 2, 3, 4, 1])

    def test_duplicate_image(self):
        with self.assertRaises(ValueError):
            parse([sample(), sample()])

    def test_changed_category(self):
        with self.assertRaises(ValueError):
            parse([sample(category=2)])

    def test_foreign_annotation(self):
        item = sample()
        item["annotations"][0]["image_id"] = 12345
        with self.assertRaises(KeyError):
            parse([item])
