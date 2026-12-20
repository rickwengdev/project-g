"""Only the deployed model is used for the primary result."""

import json
from time import perf_counter
from zipfile import ZipFile

import numpy as np

from dataset import decode
from experiments.direction.base import KEY
from experiments.direction.rivals import MODELS, Rival
from experiments.frontier.collect import Detector
from experiments.single.dataset import VAL, names

from .data import OI, OUT, ROOT, UFDD, digest


def model(k, coreml=True):
    if k in MODELS:
        return Rival(k, coreml)
    if k == "stock":
        return Detector(KEY, 640, coreml)
    if k not in ("motion", "robust", "rank_only"):
        raise ValueError(k)
    path = ROOT / (k + ".onnx")
    record = json.loads((OUT / "final.json").read_text())["exports"][k]
    if digest(path) != record["sha256"]:
        raise ValueError("Wrong model")
    return Detector(KEY, 640, coreml, file=path)


def images(split):
    if split == "wider":
        with ZipFile(VAL) as z:
            for name in names("val"):
                yield name, decode(z.read("WIDER_val/images/" + name))
    elif split == "oi":
        for key, h in json.loads((ROOT / "oi.json").read_text()).items():
            path = OI / f"{key}.jpg"
            if digest(path) != h:
                raise ValueError("Open Images content mismatch")
            yield key, decode(path.read_bytes())
    elif split == "ufdd":
        with ZipFile(UFDD) as z:
            for key, path in json.loads((ROOT / "new.json").read_text()).items():
                yield key, decode(z.read(path))
    else:
        raise ValueError(split)


def store(split, k, rows):
    p = ROOT / f"{split}_{k}.npz"
    with p.with_suffix(".partial").open("wb") as f:
        np.savez(f, **rows)
    p.with_suffix(".partial").replace(p)
    p.with_suffix(".sha").write_text(digest(p))


def direct(split, k):
    net = model(k)
    data = {}
    start = perf_counter()
    for i, (name, im) in enumerate(images(split)):
        pred = net(im)
        if not np.isfinite(pred).all():
            raise ValueError(name)
        data[name] = pred[:, [0, 1, 2, 3, -1]].copy()
        if i % 512 == 0:
            print(split, k, i, round(perf_counter() - start, 1), flush=True)
    store(split, k, data)
    print("done", split, k, len(data), round(perf_counter() - start, 1), flush=True)


if __name__ == "__main__":
    direct("wider", "robust")
