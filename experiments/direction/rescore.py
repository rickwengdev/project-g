"""Score existing, digest-verified predictions. No learning, choice or inference."""

import json
from pathlib import Path
from zipfile import ZipFile

import numpy as np

from .base import OUT, ROOT, digest
from .blind import ARMS, LOCK, labels, ufdd, unused, verify
from .followup import CONTROLS, FRESH, check
from .metrics import independent
from .public import read
from .units import pixels


def audited(split, k):
    filename = ROOT / f"{k}_{split}.npz"
    manifest, extension = (FRESH, ".sha") if split == "fresh" else (LOCK, ".receipt")
    if filename.with_suffix(extension).read_text() != digest(manifest) + digest(filename):
        raise ValueError("Prediction or selection changed")
    return read(f"{k}_{split}")


def fresh_set(seen):
    # Repeat exactly the fixed permutation and eligibility checks from followup.py.
    with ZipFile(ROOT / "annotations.zip") as z:
        prior = json.loads(z.read("annotations/ufdd_val.json"))
        obj = json.loads(z.read("annotations/ufdd_train.json"))
    import hashlib

    with ZipFile(ROOT / "images.zip") as z:
        files = {Path(n).name: n for n in z.namelist() if n.lower().endswith(".jpg")}

        def sha(im):
            return hashlib.sha256(z.read(files[Path(im["file_name"]).name])).digest()

        seen.update(sha(im) for im in prior["images"])
        pool = sorted(obj["images"], key=lambda v: v["id"])
        keys = []
        discarded = 0
        for idx in np.random.default_rng(61429).permutation(len(pool)):
            im = pool[idx]
            fp = sha(im)
            if fp in seen:
                discarded += 1
                continue
            seen.add(fp)
            if (im["width"], im["height"]) != (384, 384):
                raise ValueError("Unexpected label dimensions")
            keys.append(str(im["id"]))
            if len(keys) == 1024:
                break
    targets = {}
    for name in keys:
        rows = [r for r in obj["annotations"] if str(r["image_id"]) == name]
        boxes = np.asarray([r["bbox"] for r in rows], dtype="d").reshape(-1, 4)
        valid = np.array([not (r.get("iscrowd", 0) or r.get("ignore", 0)) for r in rows], bool)
        targets[name] = (boxes, valid & (boxes[:, 2:] > 0).all(1))
    if keys != list(audited("fresh", "balanced")):
        raise ValueError("Sample order changed")
    return targets, {
        "manifest": digest(FRESH),
        "discarded": discarded,
        "selected": "balanced",
        "first": "original selection",
        "order_sha256": hashlib.sha256("\n".join(keys).encode()).hexdigest(),
    }


def run(splits):
    verify()
    check()
    keys, seen = unused()
    for split in splits:
        if split == "ufdd":
            _, gt, excluded = ufdd(seen)
            metadata = {"manifest_sha256": digest(LOCK), "excluded": excluded}
        elif split == "unused":
            targets = labels()
            gt = {n: (targets[n][:, :4].astype("d"), targets[n][:, 4] == 0) for n in keys}
            metadata = {"manifest_sha256": digest(LOCK), "excluded": {}}
        elif split == "fresh":
            gt, metadata = fresh_set(seen.copy())
        else:
            raise ValueError(split)
        arms = CONTROLS if split == "fresh" else ARMS[split]
        rename = {"selected": "first", "balanced": "selected"} if split == "fresh" else {}
        stream = ((rename.get(k, k), audited(split, k)) for k in arms)
        external = split != "unused"
        if external:
            gt = pixels(gt)
        report = independent(stream, gt, external, normalized=False)
        report.update(
            metadata,
            unit_conversion="normalized xywh times 384" if external else "none",
            amendment_sha256=digest(OUT / "format_amendment.json"),
        )
        (OUT / f"{split}.json").write_text(json.dumps(report, indent=2) + "\n")
        print("scored", split, report["images"], report["targets"], flush=True)


if __name__ == "__main__":
    import sys

    run(sys.argv[1:])
