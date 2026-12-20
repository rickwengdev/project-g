"""New independent image panels. Only split metadata is used before model lock."""

import csv
import hashlib
import json
import re
import subprocess
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from zipfile import ZipFile

import numpy as np

from dataset import decode
from experiments.direction.base import ROOT as OLD
from experiments.direction.base import digest
from experiments.direction.blind import unused
from experiments.single.dataset import TRAIN, names
from experiments.single.dataset import labels as wider_labels

HERE = Path(__file__).resolve().parent
ROOT = OLD.parent / "robust"
OUT = HERE.parents[1] / "reports/robust"
PLAN = json.loads((HERE / "protocol.json").read_text())
FACE = "/m/0dzct"
UFDD = OLD / "images.zip"
OI = ROOT / "oi"


def ordered(seq):
    return sorted(seq, key=lambda k: hashlib.sha256(f"{PLAN['seed']}/{k}".encode()).digest())


def annotations(boxes):
    name = list(PLAN["openimages"])[0 if boxes else 1]
    path = ROOT / name
    if not path.is_file():
        subprocess.run(
            [
                "curl",
                "--max-time",
                "120",
                "--retry",
                "3",
                "-fsSL",
                f"https://storage.googleapis.com/openimages/v5/{name}",
                "-o",
                str(path),
            ],
            check=True,
        )
    if digest(path) != PLAN["openimages"][name]:
        raise ValueError("Wrong Open Images release")
    with path.open() as inp:
        for r in csv.DictReader(inp):
            if r["LabelName"] == FACE:
                yield r


def oi_download(key):
    if not re.fullmatch("[a-f0-9]{16}", key):
        raise ValueError("Invalid source ID")
    path = OI / (key + ".jpg")
    if not path.exists():
        tmp = path.with_suffix(".partial")
        ret = subprocess.run(
            [
                "curl",
                "--max-time",
                "35",
                "-fsSL",
                "--retry",
                "2",
                f"https://open-images-dataset.s3.amazonaws.com/validation/{key}.jpg",
                "-o",
                str(tmp),
            ],
            capture_output=True,
            check=False,
        )
        if ret.returncode:
            return None
        tmp.replace(path)
    try:
        img = decode(path.read_bytes())
        if min(img.shape[:2]) <= 0:
            return None
    except (ValueError, AttributeError):
        return None
    return digest(path)


def download():
    OI.mkdir(parents=True, exist_ok=True, mode=0o700)
    OUT.mkdir(parents=True, exist_ok=True)
    has = set()
    skip = set()
    for row in annotations(True):
        key = row["ImageID"]
        has.add(key)
        if any(row[f] != "0" for f in ("IsGroupOf", "IsDepiction", "IsInside")):
            skip.add(key)
    labels = {
        r["ImageID"]: int(r["Confidence"]) for r in annotations(False) if r["Source"] == "verification"
    }
    pools = [
        ordered(k for k, v in labels.items() if v == c and (k in has) == bool(c) and k not in skip)
        for c in (1, 0)
    ]
    print("eligible", list(map(len, pools)), flush=True)
    _, seen = unused()
    with ZipFile(UFDD) as z:
        for p in z.namelist():
            if p.lower().endswith(".jpg"):
                seen.add(hashlib.sha256(z.read(p)).digest())
    keys = {}
    stats = []
    with ThreadPoolExecutor(10) as pool:
        for group in pools:
            n = 0
            rejected = 0
            for i in range(0, len(group), 60):
                batch = group[i : i + 60]
                for k, h in zip(batch, pool.map(oi_download, batch), strict=True):
                    if n == 600:
                        continue
                    if h is None or bytes.fromhex(h) in seen:
                        rejected += 1
                        continue
                    keys[k] = h
                    seen.add(bytes.fromhex(h))
                    n += 1
                print("selected", len(keys), "unavailable/duplicate", rejected, flush=True)
                if not n and i >= 60:
                    raise RuntimeError("No available downloads")
                if n == 600:
                    break
            if n != 600:
                raise ValueError("Incomplete panel")
            stats.append(rejected)
    keys = {k: keys[k] for k in ordered(keys)}
    (ROOT / "oi.json").write_text(json.dumps(keys))
    print("Open Images freeze", digest(ROOT / "oi.json"), stats, flush=True)


def old_split(part):
    cache = "fresh" if part == "fit" else "ufdd"
    with np.load(OLD / f"stock_{cache}.npz") as f:
        ids = f.files
    with ZipFile(OLD / "annotations.zip") as z:
        obj = json.loads(z.read("annotations/ufdd_" + ("train" if part == "fit" else "val") + ".json"))
    paths = {Path(n).name: n for n in ZipFile(UFDD).namelist() if n.lower().endswith(".jpg")}
    files = {str(im["id"]): paths[Path(im["file_name"]).name] for im in obj["images"]}
    return {k: files[k] for k in ids}, obj


def sources(domain, part):
    if domain == "wider":
        keys = names(part)[:1024]
        return TRAIN, {name: "WIDER_train/images/" + name for name in keys}
    if domain == "ufdd":
        return UFDD, old_split(part)[0]
    raise ValueError(domain)


if __name__ == "__main__":
    download()


def ufdd_truth(keys, obj):
    from collections import defaultdict

    annotations = defaultdict(list)
    for a in obj["annotations"]:
        annotations[str(a["image_id"])].append(a)
    sizes = {str(im["id"]): (im["width"], im["height"]) for im in obj["images"]}
    result = {}
    for k in keys:
        if sizes[k] != (384, 384):
            raise ValueError("Unexpected UFDD size")
        items = annotations[k]
        boxes = np.array([a["bbox"] for a in items], dtype="d").reshape(-1, 4)
        if (
            not np.isfinite(boxes).all()
            or np.any(boxes < 0)
            or np.any(boxes[:, :2] + boxes[:, 2:] > 1.00001)
        ):
            raise ValueError("Expected normalized top-left xywh")
        valid = np.array([not (a.get("iscrowd") or a.get("ignore")) for a in items], bool)
        result[k] = (boxes * 384.0, valid & (boxes[:, 2:] > 0).all(1))
    return result


def truth(domain, part):
    if domain == "wider":
        gt = wider_labels()
        return {n: (gt[n][:, :4].astype("d"), gt[n][:, 4] == 0) for n in names(part)[:1024]}
    return ufdd_truth(*old_split(part))
