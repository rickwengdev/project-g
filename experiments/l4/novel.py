"""FDDB-256 supplementary holdout, before model predictions. No official FDDB score."""

import hashlib
import json
import math
import subprocess
import tarfile
from pathlib import Path
from zipfile import ZipFile

import numpy as np

from dataset import decode
from experiments.direction.blind import unused
from experiments.robust.data import UFDD

PROJECT = Path(__file__).resolve().parents[2]
DATA = PROJECT / "data"
ROOT = DATA / "l4/novel"
OUT = PROJECT / "reports/l4/novel"
LOCK = ROOT / "panel.json"
SEED = 920704
REV = "039e32dbad66518f2d33603eb7a54c9ff9f8ff44"
URL = f"https://huggingface.co/datasets/tahirishaq10/fddb_dataset/resolve/{REV}/"
ASSETS = {
    "FDDB-folds.tgz": "4f5a2ea975cfa9d47a988c2ad5149fd1c696eb9eaea39f5d4b52572596ca80e6",
    "originalPics.tar.gz": "db1ba0de162bcbcaa2ac4eddd8befcd6201298c11a456e31a90ed37bf307bd5b",
    "readme.txt": "d1178769707115720a9c4c6e09a0854ccac12498019ae315714f7455cbb18faa",
}
MANIFESTS = [
    "robust/oi.json",
    "robust/extra.json",
    "colab/oi.json",
    "colab/audit_oi.json",
    "budget/audit_oi.json",
    "l4/audit_oi.json",
]


def sha(p):
    with p.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def fetch():
    ROOT.mkdir(parents=True, exist_ok=True)
    for name, expected in ASSETS.items():
        target = ROOT / name
        p = target if target.is_file() else ROOT / (name + ".partial")
        if p != target:
            subprocess.run(
                [
                    "curl",
                    "-fsSL",
                    "--max-time",
                    "300",
                    "--retry",
                    "2",
                    URL + name,
                    "-o",
                    str(p),
                ],
                check=True,
            )
        if sha(p) != expected:
            raise ValueError(name)
        if p != target:
            p.replace(target)


def excluded():
    _, hashes = unused()
    counts = {"WIDER_train_val": len(hashes)}
    for f in (UFDD, DATA / "direction/WIDER_test.zip", DATA / "cross/195.zip"):
        before = len(hashes)
        with ZipFile(f) as z:
            for n in z.namelist():
                if n.lower().endswith(".jpg"):
                    hashes.add(hashlib.sha256(z.read(n)).digest())
        counts[str(f.relative_to(DATA))] = len(hashes) - before
    known = {}
    for name in MANIFESTS:
        known.update(json.loads((DATA / name).read_text()))
    if len(known) != 4528:
        raise ValueError("Unexpected Open Images cohort")
    hashes.update(bytes.fromhex(v) for v in known.values())
    counts["openimages"] = len(known)
    for f in (DATA / "agedb.tar.gz", DATA / "frontier/lfw.tgz"):
        before = len(hashes)
        with tarfile.open(f, "r|gz") as z:
            for n in z:
                if n.isfile() and n.name.lower().endswith((".jpg", ".jpeg", ".png")):
                    hashes.add(hashlib.sha256(z.extractfile(n).read()).digest())
        counts[str(f.relative_to(DATA))] = len(hashes) - before
    return hashes, counts


def rectangle(row):
    a, b, theta, x, y, valid = row
    if len(row) != 6 or not np.isfinite(row).all() or a <= 0 or b <= 0 or valid != 1:
        raise ValueError("Invalid ellipse")
    c, s = math.cos(theta), math.sin(theta)
    rx = math.hypot(a * c, b * s)
    ry = math.hypot(a * s, b * c)
    return [x - rx, y - ry, 2 * rx, 2 * ry]


def ellipses():
    if sha(ROOT / "FDDB-folds.tgz") != ASSETS["FDDB-folds.tgz"]:
        raise ValueError("Changed labels")
    gt = {}
    with tarfile.open(ROOT / "FDDB-folds.tgz") as z:
        for i in range(1, 11):
            stem = f"FDDB-folds/FDDB-fold-{i:02d}"
            names = z.extractfile(stem + ".txt").read().decode().splitlines()
            rows = iter(
                z.extractfile(stem + "-ellipseList.txt").read().decode().splitlines()
            )
            for name in names:
                if next(rows) != name or name in gt:
                    raise ValueError("Unexpected fold order")
                n = int(next(rows))
                gt[name] = [list(map(float, next(rows).split())) for _ in range(n)]
            if next(rows, None) is not None:
                raise ValueError("Trailing annotations")
    if len(gt) != 2845 or sum(map(len, gt.values())) != 5171:
        raise ValueError("Unexpected FDDB corpus")
    return gt


def prepare():
    if LOCK.exists():
        raise FileExistsError("Panel already chosen")
    OUT.mkdir(parents=True, exist_ok=True)
    fetch()
    gt = ellipses()
    old, counts = excluded()
    print("excluded", len(old), counts, flush=True)
    index = {}
    repeats = 0
    with tarfile.open(ROOT / "originalPics.tar.gz", "r|gz") as z:
        for item in z:
            name = item.name.removeprefix("originalPics/").removesuffix(".jpg")
            if item.isfile() and name in gt:
                raw = z.extractfile(item).read()
                if name in index:
                    if raw != index[name]:
                        raise ValueError("Conflicting files for an ID")
                    repeats += 1
                index[name] = raw
    if set(index) != set(gt):
        raise ValueError(f"Incomplete image source: {len(index)}")
    hashes = {k: hashlib.sha256(v).digest() for k, v in index.items()}
    known = set(old)
    panel = {}
    outside = 0
    for name in sorted(
        gt, key=lambda k: hashlib.sha256(f"{SEED}:{k}".encode()).digest()
    ):
        h = hashes[name]
        if h in known:
            continue
        known.add(h)
        if len(panel) == 256:
            continue
        frame = decode(index[name])
        height, width = frame.shape[:2]
        for row in gt[name]:
            x, y, w, hgt = rectangle(row)
            if x + w <= 0 or y + hgt <= 0 or x >= width or y >= height:
                raise ValueError(f"Outside image {name}")
            outside += int(x < 0 or y < 0 or x + w > width or y + hgt > height)
        panel[name] = h.hex()
        path = ROOT / (h.hex() + ".jpg")
        path.write_bytes(index[name])
    if len(panel) != 256:
        raise ValueError("Not enough unique photos")
    payload = json.dumps(panel, indent=2) + "\n"
    with LOCK.open("x") as f:
        f.write(payload)
    summary = {
        "domain": "FDDB",
        "method": "supplementary local tight ellipse enclosure, untrimmed continuous pixel xywh, not official FDDB",
        "seed": SEED,
        "order": "sha256(seed:FDDB-image-name) ascending",
        "source": URL,
        "upstream_sha256": ASSETS,
        "duplicate_archive_entries": repeats,
        "prior_unique_bytes": len(old),
        "prior_counts": counts,
        "overlap_prior_full_fddb": sum(h in old for h in hashes.values()),
        "unique_eligible": len(known) - len(old),
        "images": len(panel),
        "boxes": sum(len(gt[k]) for k in panel),
        "partially_outside": outside,
        "sha256": sha(LOCK),
    }
    (OUT / "panel.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(summary, flush=True)


def _panel():
    if sha(LOCK) != json.loads((OUT / "panel.json").read_text())["sha256"]:
        raise ValueError("Changed FDDB selection")
    return json.loads(LOCK.read_text())


def images():
    for name, h in _panel().items():
        raw = (ROOT / (h + ".jpg")).read_bytes()
        if hashlib.sha256(raw).hexdigest() != h:
            raise ValueError("Changed image")
        yield name, decode(raw)


def ground_truth():
    gt = ellipses()
    return {
        k: (
            np.array([rectangle(r) for r in gt[k]], dtype=np.float64).reshape(-1, 4),
            np.ones(len(gt[k]), bool),
        )
        for k in _panel()
    }


if __name__ == "__main__":
    prepare()
