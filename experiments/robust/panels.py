"""Build disjoint cohorts and bind selected image bytes to the experiment."""

import hashlib
import json
from pathlib import Path
from zipfile import ZipFile

import numpy as np
from PIL import Image

from experiments.direction.blind import unused

from .data import OI, ROOT, UFDD, annotations, digest, old_split, ordered, ufdd_truth


def prepare():
    _, seen = unused()
    used = set()
    for part in ("fit", "dev"):
        used.update(old_split(part)[0].values())
    if len(used) != 1652:
        raise ValueError("Previous UFDD split changed")
    oi = json.loads((ROOT / "oi.json").read_text())
    if len(oi) != 1200:
        raise ValueError("Incomplete Open Images cohort")
    for k, h in oi.items():
        if digest(OI / (k + ".jpg")) != h or bytes.fromhex(h) in seen:
            raise ValueError("Open Images overlap")
        seen.add(bytes.fromhex(h))
    new = {}
    with ZipFile(UFDD) as z:
        members = [k for k in z.namelist() if k.lower().endswith(".jpg")]
        if not used.issubset(members):
            raise ValueError("Missing previous cohort")
        for n in used:
            seen.add(hashlib.sha256(z.read(n)).digest())
        for key in ordered(set(members) - used):
            h = hashlib.sha256(z.read(key)).digest()
            if h in seen:
                continue
            new[Path(key).name] = key
            seen.add(h)
            if len(new) == 1024:
                break
    if len(new) != 1024 or used.intersection(new.values()):
        raise ValueError("UFDD overlap")
    (ROOT / "new.json").write_text(json.dumps(new))


def gt_for(split):
    if split == "oi":
        keys = json.loads((ROOT / "oi.json").read_text())
        temp = {k: [] for k in keys}
        verification = {
            r["ImageID"]: int(r["Confidence"])
            for r in annotations(False)
            if r["Source"] == "verification"
        }
        for row in annotations(True):
            k = row["ImageID"]
            if k not in temp:
                continue
            if any(row[f] != "0" for f in ("IsGroupOf", "IsDepiction", "IsInside")):
                raise ValueError("Unsupported group")
            a, b, c, d = [float(row[n]) for n in ("XMin", "YMin", "XMax", "YMax")]
            if not (0 <= a < c <= 1 and 0 <= b < d <= 1):
                raise ValueError("Invalid normalized bounds")
            temp[k].append([a, b, c - a, d - b])
        gt = {}
        for k, rows in temp.items():
            with Image.open(OI / (k + ".jpg")) as image:
                w, h = image.size
                if image.getexif().get(274, 1) != 1:
                    raise ValueError("Rotation required")
            if verification[k] != int(bool(rows)):
                raise ValueError("Verification conflict")
            gt[k] = (np.asarray(rows, dtype="d").reshape(-1, 4) * [w, h, w, h], np.ones(len(rows), bool))
        if sum(len(boxes) == 0 for boxes, _ in gt.values()) != 600:
            raise ValueError("Unbalanced cohort")
        return gt
    if split != "ufdd":
        raise ValueError(split)
    keys = json.loads((ROOT / "new.json").read_text())
    with ZipFile(UFDD.parent / "annotations.zip") as z:
        data = json.loads(z.read("annotations/ufdd_train.json"))
    mapping = {Path(im["file_name"]).name: str(im["id"]) for im in data["images"]}
    labels = ufdd_truth([mapping[k] for k in keys], data)
    return {k: labels[mapping[k]] for k in keys}


if __name__ == "__main__":
    prepare()
