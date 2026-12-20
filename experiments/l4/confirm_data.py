"""Fresh, non-overlapping image panels for the predeclared shift-only follow-up."""

import hashlib
import json
import tarfile
from concurrent.futures import ThreadPoolExecutor
from zipfile import ZipFile

import numpy as np
from PIL import Image

from dataset import decode
from experiments.robust.data import (
    OI,
    UFDD,
    annotations,
    digest,
    oi_download,
    old_split,
    ufdd_truth,
)

from . import novel
from .common import HERE, ROOT
from .panels import BUDGET, COLAB, PRIOR

P = ROOT / "confirm"
PLAN = json.loads((HERE / "confirm.json").read_text())


def order(items):
    return sorted(
        items, key=lambda n: hashlib.sha256(f"{PLAN['seed']}:{n}".encode()).digest()
    )


def table(s):
    return json.loads((P / (s + ".json")).read_text())


def prepare():
    if (P / "oi.json").exists():
        raise ValueError("Existing panel")
    P.mkdir(exist_ok=True)
    seen, _ = novel.excluded()
    # excluded() includes the complete UFDD archive. Rebuild the eligible pool
    # using all non-UFDD sources and an explicit list of past UFDD member IDs.
    prev = set(json.loads((PRIOR / "new.json").read_text()).values())
    for folder, stem in [
        (COLAB, "ufdd"),
        (COLAB, "audit_ufdd"),
        (BUDGET, "audit_ufdd"),
        (ROOT, "audit_ufdd"),
    ]:
        prev.update(json.loads((folder / (stem + ".json")).read_text()).values())
    for part in ["fit", "dev"]:
        prev.update(old_split(part)[0].values())
    if len(prev) != 4980:
        raise ValueError("UFDD cohort drift")
    used_oi = set()
    for name in novel.MANIFESTS:
        used_oi.update(json.loads((novel.DATA / name).read_text()))
    if len(used_oi) != 4528:
        raise ValueError("OI cohort drift")
    old = novel._panel()
    seen.update(bytes.fromhex(h) for h in old.values())
    novel.fetch()
    gt = novel.ellipses()
    index = {}
    with tarfile.open(novel.ROOT / "originalPics.tar.gz", "r|gz") as z:
        for item in z:
            k = item.name.removeprefix("originalPics/").removesuffix(".jpg")
            if item.isfile() and k in gt:
                index[k] = z.extractfile(item).read()
    fd = {}
    for k in order(set(index) - set(old)):
        h = hashlib.sha256(index[k]).digest()
        if h not in seen and len(fd) < 256:
            fd[k] = h.hex()
            (novel.ROOT / (h.hex() + ".jpg")).write_bytes(index[k])
        seen.add(h)
    if len(fd) != 256:
        raise ValueError("FDDB cohort")
    (P / "fddb.json").write_text(json.dumps(fd))
    # Re-read WIDER hashes for the UFDD split; re-add every OI and FDDB hash.
    from experiments.direction.blind import unused

    _, exclude = unused()
    for f in novel.MANIFESTS:
        exclude.update(
            bytes.fromhex(h) for h in json.loads((novel.DATA / f).read_text()).values()
        )
    exclude.update(hashlib.sha256(b).digest() for b in index.values())
    del index
    with ZipFile(UFDD) as z:
        sha = {
            k: hashlib.sha256(z.read(k)).digest()
            for k in z.namelist()
            if k.lower().endswith(".jpg")
        }
    exclude.update(sha[k] for k in prev)
    uf = {}
    for k in order(set(sha) - prev):
        if sha[k] in exclude:
            continue
        uf[k.split("/")[-1]] = k
        exclude.add(sha[k])
        if len(uf) == 256:
            break
    if len(uf) != 256:
        raise ValueError("UFDD cohort")
    (P / "ufdd.json").write_text(json.dumps(uf))
    has = set()
    bad = set(used_oi)
    for r in annotations(True):
        has.add(r["ImageID"])
        if any(r[q] != "0" for q in ["IsGroupOf", "IsDepiction", "IsInside"]):
            bad.add(r["ImageID"])
    labels = {
        r["ImageID"]: int(r["Confidence"])
        for r in annotations(False)
        if r["Source"] == "verification"
    }
    result = {}
    with ThreadPoolExecutor(10) as pool:
        for positive in [0, 1]:
            ids = order(
                k
                for k, v in labels.items()
                if v == positive and k not in bad and (k in has) == bool(v)
            )
            n = 0
            for i in range(0, len(ids), 32):
                keys = ids[i : i + 32]
                for k, h in zip(keys, pool.map(oi_download, keys), strict=True):
                    if not h or bytes.fromhex(h) in seen:
                        continue
                    with Image.open(OI / (k + ".jpg")) as im:
                        if im.getexif().get(274, 1) != 1:
                            continue
                    seen.add(bytes.fromhex(h))
                    result[k] = h
                    n += 1
                    if n == 128:
                        break
                print(len(result), flush=True)
                if n == 128:
                    break
            if n != 128:
                raise ValueError("Insufficient Open Images")
    (P / "oi.json").write_text(json.dumps({k: result[k] for k in order(result)}))


def images(s):
    items = table(s)
    if s == "ufdd":
        with ZipFile(UFDD) as z:
            for k, n in items.items():
                yield k, decode(z.read(n))
    else:
        for k, h in items.items():
            p = OI / (k + ".jpg") if s == "oi" else novel.ROOT / (h + ".jpg")
            if digest(p) != h:
                raise ValueError(k)
            yield k, decode(p.read_bytes())


def truth(s):
    keys = table(s)
    if s == "ufdd":
        with ZipFile(UFDD.parent / "annotations.zip") as z:
            data = json.loads(z.read("annotations/ufdd_train.json"))
        ids = {im["file_name"].split("/")[-1]: str(im["id"]) for im in data["images"]}
        targets = ufdd_truth([ids[k] for k in keys], data)
        return {k: targets[ids[k]] for k in keys}
    if s == "fddb":
        gt = novel.ellipses()
        return {
            k: (
                np.array([novel.rectangle(v) for v in gt[k]], "d").reshape(-1, 4),
                np.ones(len(gt[k]), bool),
            )
            for k in keys
        }
    boxes = {k: [] for k in keys}
    for r in annotations(True):
        k = r["ImageID"]
        if k in boxes:
            x, y, a, b = [float(r[t]) for t in ("XMin", "YMin", "XMax", "YMax")]
            if not 0 <= x < a <= 1 or not 0 <= y < b <= 1:
                raise ValueError(k)
            boxes[k].append([x, y, a - x, b - y])
    out = {}
    for k, v in boxes.items():
        with Image.open(OI / (k + ".jpg")) as img:
            w, h = img.size
        out[k] = (np.array(v, "d").reshape(-1, 4) * [w, h, w, h], np.ones(len(v), bool))
    return out


if __name__ == "__main__":
    prepare()
