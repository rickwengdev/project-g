"""Choose disjoint evaluation IDs before collecting any scores."""

import hashlib
import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from zipfile import ZipFile

import numpy as np
from PIL import Image

from dataset import decode
from experiments.direction.blind import unused
from experiments.robust.data import (
    OI,
    UFDD,
    annotations,
    digest,
    oi_download,
    old_split,
    ufdd_truth,
)
from experiments.robust.data import ROOT as PRIOR

HERE = Path(__file__).resolve().parent
ROOT = PRIOR.parent / "colab"
OUT = HERE.parents[1] / "reports/colab"
PLAN = json.loads((HERE / "protocol.json").read_text())


def order(items):
    return sorted(items, key=lambda s: hashlib.sha256(f"{PLAN['seed']}:{s}".encode()).digest())


def prepare():
    oi_old = {}
    for filename in ("oi.json", "extra.json"):
        oi_old.update(json.loads((PRIOR / filename).read_text()))
    if len(oi_old) != 2224:
        raise ValueError("Missing previous panels")
    _, seen = unused()
    seen.update(bytes.fromhex(h) for h in oi_old.values())
    past = set(json.loads((PRIOR / "new.json").read_text()).values())
    for part in ("fit", "dev"):
        past.update(old_split(part)[0].values())
    if len(past) != 2676:
        raise ValueError("UFDD records changed")
    uf = {}
    with ZipFile(UFDD) as z:
        sha = {
            name: hashlib.sha256(z.read(name)).digest()
            for name in z.namelist()
            if name.lower().endswith(".jpg")
        }
        seen.update(sha[n] for n in past)
        for n in order(set(sha) - past):
            if sha[n] not in seen:
                seen.add(sha[n])
                uf[Path(n).name] = n
                if len(uf) == 768:
                    break
        seen.update(sha.values())
    if len(uf) != 768:
        raise ValueError("UFDD cohort incomplete")
    (ROOT / "ufdd.json").write_text(json.dumps(uf))
    verified = {
        r["ImageID"]: int(r["Confidence"]) for r in annotations(False) if r["Source"] == "verification"
    }
    face = set()
    avoid = set(oi_old)
    for r in annotations(True):
        k = r["ImageID"]
        face.add(k)
        if any(r[t] != "0" for t in ("IsGroupOf", "IsDepiction", "IsInside")):
            avoid.add(k)
    oi = {}
    with ThreadPoolExecutor(10) as pool:
        for c in (0, 1):
            ids = order(
                k for k, v in verified.items() if v == c and (k in face) == bool(c) and k not in avoid
            )
            n = 0
            for offset in range(0, len(ids), 48):
                batch = ids[offset : offset + 48]
                for k, h in zip(batch, pool.map(oi_download, batch), strict=True):
                    if n == 384:
                        break
                    if h and bytes.fromhex(h) not in seen:
                        with Image.open(OI / (k + ".jpg")) as img:
                            if img.getexif().get(274, 1) != 1:
                                continue
                        oi[k] = h
                        n += 1
                        seen.add(bytes.fromhex(h))
                print(len(oi), flush=True)
                if n == 384:
                    break
            if n != 384:
                raise ValueError("Incomplete Open Images panel")
    (ROOT / "oi.json").write_text(json.dumps({k: oi[k] for k in order(oi)}))
    print("Cohorts ready", flush=True)


def frames(split):
    items = json.loads((ROOT / (split + ".json")).read_text())
    if split == "ufdd":
        with ZipFile(UFDD) as z:
            for k, n in items.items():
                yield k, decode(z.read(n))
    elif split == "oi":
        for k, h in items.items():
            p = OI / (k + ".jpg")
            if h != digest(p):
                raise ValueError("Changed image")
            yield k, decode(p.read_bytes())
    else:
        raise ValueError(split)


def ground_truth(split):
    items = json.loads((ROOT / (split + ".json")).read_text())
    if split == "ufdd":
        with ZipFile(UFDD.parent / "annotations.zip") as z:
            obj = json.loads(z.read("annotations/ufdd_train.json"))
        mapping = {Path(im["file_name"]).name: str(im["id"]) for im in obj["images"]}
        gt = ufdd_truth([mapping[k] for k in items], obj)
        return {k: gt[mapping[k]] for k in items}
    groups = {k: [] for k in items}
    for r in annotations(True):
        k = r["ImageID"]
        if k not in groups:
            continue
        a, b, c, d = [float(r[t]) for t in ("XMin", "YMin", "XMax", "YMax")]
        if not (0 <= a < c <= 1 and 0 <= b < d <= 1):
            raise ValueError("Invalid xyxy")
        groups[k].append([a, b, c - a, d - b])
    gt = {}
    for k, boxes in groups.items():
        with Image.open(OI / (k + ".jpg")) as im:
            w, h = im.size
        gt[k] = (np.array(boxes, "d").reshape(-1, 4) * [w, h, w, h], np.ones(len(boxes), bool))
    if sum(len(b) == 0 for b, v in gt.values()) != 384:
        raise ValueError("Bad balance")
    return gt


if __name__ == "__main__":
    prepare()
