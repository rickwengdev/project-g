"""Reserve never-scored images to measure the zero-shot transfer study."""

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

from experiments.colab.panels import PRIOR, ROOT as COLAB

BUDGET = COLAB.parent / "budget"


def order(items):
    return sorted(items, key=lambda k: hashlib.sha256(f"920703:{k}".encode()).digest())


ROOT = COLAB.parent / "l4"


def prepare():
    ROOT.mkdir(parents=True, exist_ok=True)
    if (ROOT / "audit_oi.json").exists():
        raise FileExistsError("Panel exists")
    _, seen = unused()
    known = {}
    for f in (
        PRIOR / "oi.json",
        PRIOR / "extra.json",
        COLAB / "oi.json",
        COLAB / "audit_oi.json",
        BUDGET / "audit_oi.json",
    ):
        known.update(json.loads(f.read_text()))
    if len(known) != 4016:
        raise ValueError("Wrong earlier Open Images panel")
    seen.update(bytes.fromhex(v) for v in known.values())
    past = set(json.loads((PRIOR / "new.json").read_text()).values()) | set(
        json.loads((COLAB / "ufdd.json").read_text()).values()
    )
    past.update(json.loads((COLAB / "audit_ufdd.json").read_text()).values())
    past.update(json.loads((BUDGET / "audit_ufdd.json").read_text()).values())
    for part in ("fit", "dev"):
        past.update(old_split(part)[0].values())
    if len(past) != 4468:
        raise ValueError("Wrong earlier UFDD panel")
    uf = {}
    with ZipFile(UFDD) as z:
        sha = {
            n: hashlib.sha256(z.read(n)).digest()
            for n in z.namelist()
            if n.lower().endswith(".jpg")
        }
        seen.update(sha[k] for k in past)
        for k in order(set(sha) - past):
            if sha[k] in seen:
                continue
            uf[Path(k).name] = k
            seen.add(sha[k])
            if len(uf) == 512:
                break
        seen.update(sha.values())
    if len(uf) != 512:
        raise ValueError("UFDD incomplete")
    (ROOT / "audit_ufdd.json").write_text(json.dumps(uf))
    has = set()
    avoid = set(known)
    for r in annotations(True):
        has.add(r["ImageID"])
        if any(r[t] != "0" for t in ("IsGroupOf", "IsDepiction", "IsInside")):
            avoid.add(r["ImageID"])
    labels = {
        r["ImageID"]: int(r["Confidence"])
        for r in annotations(False)
        if r["Source"] == "verification"
    }
    oi = {}
    with ThreadPoolExecutor(10) as pool:
        for c in (0, 1):
            keys = order(
                k
                for k, v in labels.items()
                if v == c and (k in has) == bool(c) and k not in avoid
            )
            n = 0
            for off in range(0, len(keys), 32):
                batch = keys[off : off + 32]
                for k, h in zip(batch, pool.map(oi_download, batch), strict=True):
                    if n == 256:
                        break
                    if not h or bytes.fromhex(h) in seen:
                        continue
                    with Image.open(OI / (k + ".jpg")) as im:
                        if im.getexif().get(274, 1) != 1:
                            continue
                    oi[k] = h
                    seen.add(bytes.fromhex(h))
                    n += 1
                print(len(oi), flush=True)
                if n == 256:
                    break
            if n != 256:
                raise ValueError("Not enough Open Images")
    (ROOT / "audit_oi.json").write_text(json.dumps({k: oi[k] for k in order(oi)}))


def images(split):
    group = json.loads((ROOT / f"audit_{split}.json").read_text())
    if split == "ufdd":
        with ZipFile(UFDD) as z:
            for k, name in group.items():
                yield k, decode(z.read(name))
    elif split == "oi":
        for k, h in group.items():
            p = OI / (k + ".jpg")
            if digest(p) != h:
                raise ValueError(k)
            yield k, decode(p.read_bytes())
    else:
        raise ValueError(split)


def ground_truth(split):
    keys = json.loads((ROOT / f"audit_{split}.json").read_text())
    if split == "ufdd":
        with ZipFile(UFDD.parent / "annotations.zip") as z:
            obj = json.loads(z.read("annotations/ufdd_train.json"))
        ids = {Path(im["file_name"]).name: str(im["id"]) for im in obj["images"]}
        gt = ufdd_truth([ids[k] for k in keys], obj)
        return {k: gt[ids[k]] for k in keys}
    gt = {}
    temp = {k: [] for k in keys}
    for r in annotations(True):
        if r["ImageID"] not in keys:
            continue
        a, b, c, d = [float(r[t]) for t in ("XMin", "YMin", "XMax", "YMax")]
        if not (0 <= a < c <= 1 and 0 <= b < d <= 1):
            raise ValueError("Bad box")
        temp[r["ImageID"]].append([a, b, c - a, d - b])
    for k, boxes in temp.items():
        with Image.open(OI / (k + ".jpg")) as im:
            w, h = im.size
        gt[k] = (
            np.array(boxes, "d").reshape(-1, 4) * [w, h, w, h],
            np.ones(len(boxes), bool),
        )
    if sum(not len(t) for t, v in gt.values()) != 256:
        raise ValueError("Invalid balance")
    return gt


if __name__ == "__main__":
    prepare()
