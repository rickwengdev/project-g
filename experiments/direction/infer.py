"""Real ONNX endpoints. The blind pass does not compute or log metrics."""

import json
from time import perf_counter
from zipfile import ZipFile

import numpy as np

from dataset import decode
from experiments.frontier.collect import Detector
from experiments.single.dataset import VAL, names

from .base import KEY, OUT, ROOT, digest
from .rivals import MODELS, Rival


def model(name, coreml=True):
    if name in MODELS:
        return Rival(name, coreml)
    if name == "stock":
        return Detector(KEY, 640, coreml)
    if name not in ("selected", "start", "geometry"):
        raise ValueError(name)
    path = ROOT / f"{name}.onnx"
    info = json.loads(
        (
            OUT / ({"start": "start", "geometry": "geometry", "selected": "selection"}[name] + ".json")
        ).read_text()
    )
    if digest(path) != info.get("export", info)["sha256"]:
        raise ValueError("Bad export")
    return Detector(KEY, 640, coreml, file=path)


def predict(name, split, source, keys):
    net = model(name)
    results = {}
    tic = perf_counter()
    with ZipFile(source) as z:
        for i, (key, member) in enumerate(keys.items()):
            im = decode(z.read(member))
            rows = net(im)
            if not np.isfinite(rows).all():
                raise ValueError("Non-finite detection")
            results[key] = rows[:, [0, 1, 2, 3, -1]].copy()
            if i % 512 == 0:
                print(split, name, i, round(perf_counter() - tic, 1), flush=True)
    dest = ROOT / f"{name}_{split}.npz"
    tmp = dest.with_suffix(".tmp")
    with tmp.open("wb") as f:
        np.savez(f, **results)
    tmp.replace(dest)
    print("done", split, name, len(keys), flush=True)


if __name__ == "__main__":
    predict("selected", "val", VAL, {n: "WIDER_val/images/" + n for n in names("val")})
