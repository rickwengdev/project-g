"""Local-only records. Audit source differences without access to predictions."""

import hashlib
import json
from collections import defaultdict
from functools import lru_cache
from pathlib import Path
from zipfile import ZipFile

import cv2
import numpy as np

from .protocol import (
    COCO_IDS,
    DATA,
    LOCK,
    RECEIPT,
    REPORT,
    digest,
    partition_key,
    read,
    seal,
    verify,
)

FILES = {
    "coco": ["annotations/instances_val2017.json"],
    "sama": [f"sama_coco_coco_format_val_{i}.json" for i in range(5)],
    "rem": ["instances_valrem.json"],
}
SPLIT = DATA / "split.json"
AUDIT = REPORT / "inventory.json"


def check(k):
    p = DATA / (k + ".zip")
    manifest = read(RECEIPT)
    if (
        digest(LOCK) != manifest["design"]
        or digest(p) != manifest["inputs"][k]["sha256"]
    ):
        raise ValueError(k)
    return p


@lru_cache(maxsize=3)
def source(key):
    index = {}
    names = {}
    labels = defaultdict(list)
    annids = []
    with ZipFile(check(key)) as z:
        for file in FILES[key]:
            if z.getinfo(file).file_size > 200_000_000:
                raise ValueError("Unexpected size")
            q = json.loads(z.read(file))
            cats = {v["id"]: v["name"] for v in q["categories"]}
            if tuple(sorted(cats)) != COCO_IDS or (names and cats != names):
                raise ValueError("Inconsistent category IDs")
            names = cats
            by_id = {}
            for row in q["images"]:
                image = int(Path(row["file_name"]).stem)
                if image in index or row["id"] in by_id:
                    raise ValueError("Duplicate image")
                by_id[row["id"]] = image
                index[image] = (row["width"], row["height"])
            for a in q["annotations"]:
                i = by_id[a["image_id"]]
                annids.append(a["id"])
                x, y, w, h = map(float, a["bbox"])
                cat = a["category_id"]
                crowd = int(a.get("iscrowd", 0))
                if (
                    cat not in names
                    or crowd not in (0, 1)
                    or not np.isfinite([x, y, w, h]).all()
                ):
                    raise ValueError("Bad annotation")
                labels[i].append((x, y, w, h, cat, crowd))
    rows = {k: np.array(labels[k], float).reshape(-1, 6) for k in index}
    return index, rows, names, len(annids) - len(set(annids))


def frame(z, i):
    b = z.read(f"val2017/{i:012d}.jpg")
    im = cv2.imdecode(
        np.frombuffer(b, np.uint8), cv2.IMREAD_COLOR | cv2.IMREAD_IGNORE_ORIENTATION
    )
    if im is None:
        raise ValueError(i)
    return b, im


def summary():
    verify()
    index, _, names, _ = source("coco")
    info = {}
    shared = set(index)
    for key in FILES:
        dims, labels, cats, collisions = source(key)
        if cats != names or any(
            dims[k] != index[k] for k in dims.keys() & index.keys()
        ):
            raise ValueError("Ontology or dimension mismatch " + key)
        shared.intersection_update(dims)
        v = np.vstack(list(labels.values()))
        info[key] = {
            "images": len(dims),
            "labels": len(v),
            "reused_annotation_ids": collisions,
            "crowds": int(v[:, 5].sum()),
            "degenerate": int((v[:, 2:4] <= 0).any(1).sum()),
            "empty": sum(not len(x) for x in labels.values()),
        }
        print(key, info[key], flush=True)
    if shared != set(index) or len(shared) != 5000:
        raise ValueError("Investigate coverage")
    used = set()
    seen = set()
    keep = []
    with ZipFile(check("images")) as z:
        for i in sorted(shared, key=partition_key):
            b, im = frame(z, i)
            if im.shape[1::-1] != index[i]:
                raise ValueError((i, im.shape, index[i]))
            u = hashlib.sha256(b).hexdigest()
            h = hashlib.sha256(im.tobytes()).hexdigest()
            if u not in used and h not in seen:
                keep.append(i)
            used.add(u)
            seen.add(h)
    splits = {"calibration": keep[:1000], "A": keep[1000:3000], "B": keep[3000:]}
    if len(splits["B"]) < 1900:
        raise ValueError("Insufficient coverage")
    seal(SPLIT, splits)
    seal(
        AUDIT,
        {
            "lock": digest(LOCK),
            "archives": digest(RECEIPT),
            "split": digest(SPLIT),
            "sizes": {k: len(v) for k, v in splits.items()},
            "coverage": info,
            "unique_file": len(used),
            "unique_pixels": len(seen),
            "images": len(shared),
            "categories": len(names),
            "parser": digest(__file__),
            "notes": "Preserve all original boxes, including degenerate annotations if present. Allocate sequential unique annotation IDs in COCO API adapter, retaining list order. No photo filenames or boxes in this report.",
        },
    )
    print("retained", len(keep), flush=True)


def split():
    record = read(AUDIT)
    if (
        digest(SPLIT) != record["split"]
        or digest(RECEIPT) != record["archives"]
        or record["parser"] != digest(__file__)
        or record["lock"] != digest(LOCK)
    ):
        raise ValueError("Inventory changed")
    return read(SPLIT)


if __name__ == "__main__":
    summary()
