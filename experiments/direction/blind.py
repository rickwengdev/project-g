"""Prospective local holdouts. Lock the pipeline before any external annotation is read."""

import hashlib
import json
from collections import defaultdict
from pathlib import Path
from zipfile import ZipFile

import numpy as np

from experiments.frontier.assets import path
from experiments.single.dataset import PLAN as SPLITS
from experiments.single.dataset import TRAIN, VAL, labels, names

from .base import HERE, KEY, OUT, PLAN, ROOT, digest
from .infer import predict
from .metrics import independent
from .public import read

ARMS = {
    "ufdd": ["stock", "start", "selected", "geometry", "yolo11m", "yolo5m"],
    "unused": ["stock", "start", "selected"],
}
LOCK = OUT / "freeze.json"


def bundle():
    source = HERE.parent.parent
    files = [
        *(
            HERE / (mod + ".py")
            for mod in (
                "assets",
                "base",
                "blind",
                "extent",
                "fit",
                "infer",
                "metrics",
                "public",
                "rank",
                "rivals",
                "units",
            )
        ),
        HERE / "protocol.json",
        HERE / "assets.json",
        source / "experiments/single/protocol.json",
        source / "experiments/frontier/assets.json",
        *source.glob("experiments/single/*.py"),
        *source.glob("experiments/frontier/*.py"),
        *(source / k for k in ("native.py", "engine.py", "silicon.py", "dataset.py", "kernels.cpp")),
    ]
    artifacts = [ROOT / (k + ".onnx") for k in ("start", "selected", "geometry", "yolo5m", "yolo11m")]
    artifacts.extend(
        [
            path(KEY),
            ROOT / "maps.npz",
            TRAIN,
            VAL,
            VAL.parent / "split.zip",
            ROOT / "images.zip",
            ROOT / "annotations.zip",
        ]
    )
    return {str(p.relative_to(source)): digest(p) for p in sorted(files + artifacts)}


def unused():
    hashes = set()
    with ZipFile(VAL) as z:
        for n in names("val"):
            hashes.add(hashlib.sha256(z.read("WIDER_val/images/" + n)).digest())
    eligible = []
    prefix = "WIDER_train/images/"
    with ZipFile(TRAIN) as z:
        for member in sorted(n for n in z.namelist() if n.startswith(prefix) and n.endswith(".jpg")):
            h = hashlib.sha256(z.read(member)).digest()
            if h not in hashes:
                hashes.add(h)
                eligible.append(member[len(prefix) :])
    perm = np.random.default_rng(SPLITS["seed"]).permutation(eligible).tolist()
    previous = names("fit") + names("dev") + names("reserve")
    if perm[: len(previous)] != previous or len(perm) != 12877:
        raise ValueError("Bad permutation")
    chosen = perm[len(previous) : len(previous) + 2048]
    if len(set(chosen) - set(previous)) != 2048:
        raise ValueError("Non-disjoint sample")
    return {n: prefix + n for n in chosen}, hashes


def seal():
    if LOCK.exists():
        raise FileExistsError("Use the existing frozen manifest")
    files = bundle()
    for f in ("images.zip", "annotations.zip"):
        if files["data/direction/" + f] != PLAN["external"][f]:
            raise ValueError("UFDD hash mismatch")
    keys, _ = unused()
    manifest = {
        "sha256": files,
        "models": ARMS,
        "unused_order_sha256": hashlib.sha256("\n".join(keys).encode()).hexdigest(),
        "design": "Signed geometry and shape-conditioned score, frozen before reading UFDD annotations. All listed comparisons run, no reselection.",
    }
    with LOCK.open("x") as out:
        out.write(json.dumps(manifest, indent=2) + "\n")


def verify():
    frozen = json.loads(LOCK.read_text())
    if frozen["sha256"] != bundle() or frozen["models"] != ARMS:
        raise ValueError("Frozen protocol mismatch")
    return frozen


def ufdd(exclude):
    with ZipFile(ROOT / "annotations.zip") as z:
        obj = json.loads(z.read("annotations/ufdd_val.json"))
    records = defaultdict(list)
    for row in obj["annotations"]:
        records[row["image_id"]].append(row)
    if len(obj["images"]) != 628 or len(obj["annotations"]) != 1131:
        raise ValueError("Check pinned split")
    keys = {}
    gt = {}
    counts = {"overlap_wider": 0, "duplicate": 0}
    seen = set()
    with ZipFile(ROOT / "images.zip") as z:
        paths = {Path(n).name: n for n in z.namelist() if n.lower().endswith(".jpg")}
        for im in sorted(obj["images"], key=lambda im: im["id"]):
            member = paths[Path(im["file_name"]).name]
            sha = hashlib.sha256(z.read(member)).digest()
            if sha in exclude:
                counts["overlap_wider"] += 1
                continue
            if sha in seen:
                counts["duplicate"] += 1
                continue
            seen.add(sha)
            items = records[im["id"]]
            boxes = np.array([row["bbox"] for row in items], dtype="d").reshape(-1, 4)
            if (int(im["width"]), int(im["height"])) != (384, 384) or not np.isfinite(boxes).all():
                raise ValueError("Invalid COCO format")
            valid = np.array(
                [not (row.get("iscrowd", 0) or row.get("ignore", 0)) for row in items], bool
            )
            valid &= (boxes[:, 2:] > 0).all(1)
            k = str(im["id"])
            gt[k] = (boxes, valid)
            keys[k] = member
    return keys, gt, counts


def run():
    frozen = verify()
    holdout, seen = unused()
    if hashlib.sha256("\n".join(holdout).encode()).hexdigest() != frozen["unused_order_sha256"]:
        raise ValueError("Bad holdout")
    external, external_gt, counts = ufdd(seen)
    internal = labels()
    unused_gt = {n: (internal[n][:, :4].astype("d"), internal[n][:, 4] == 0) for n in holdout}
    sets = {"ufdd": (ROOT / "images.zip", external, external_gt), "unused": (TRAIN, holdout, unused_gt)}
    for split, (archive, keys, _) in sets.items():
        for arm in ARMS[split]:
            dest = ROOT / f"{arm}_{split}.npz"
            receipt = dest.with_suffix(".receipt")
            if dest.exists() and receipt.exists() and receipt.read_text() == digest(LOCK) + digest(dest):
                continue
            predict(arm, split, archive, keys)
            receipt.write_text(digest(LOCK) + digest(dest))
    verify()
    for split, (_, _, gt) in sets.items():
        stream = ((a, read(f"{a}_{split}")) for a in ARMS[split])
        report = independent(stream, gt, split == "ufdd")
        report.update(manifest_sha256=digest(LOCK), excluded=counts if split == "ufdd" else {})
        (OUT / f"{split}.json").write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    import sys

    if "--seal" in sys.argv:
        seal()
    else:
        run()
