"""Run the exported, single-pass model through the unmodified frontier decoder."""

import hashlib
import time
from zipfile import ZipFile

import numpy as np

from dataset import decode
from experiments.frontier.collect import Detector

from .dataset import LOCAL, VAL, names


def artifact(key, tag="folded"):
    if key not in ("scrfd10", "scrfd34", "scrfd34plain"):
        raise ValueError(key)
    return LOCAL / f"{key}_{tag}.onnx"


def collect(key, tag="folded"):
    model = artifact(key, tag)
    digest = hashlib.sha256(model.read_bytes()).hexdigest()
    net = Detector(key, file=model)
    start = time.monotonic()
    data = {}
    with ZipFile(VAL) as z:
        for i, name in enumerate(names("val")):
            img = decode(z.read("WIDER_val/images/" + name))
            pred = net(img)
            if not np.isfinite(pred).all():
                raise ValueError(name)
            data[name] = pred[:, [0, 1, 2, 3, -1]].copy()
            if i % 512 == 0:
                print(key, tag, i, round(time.monotonic() - start, 1), flush=True)
    if digest != hashlib.sha256(model.read_bytes()).hexdigest():
        raise RuntimeError("Model changed during inference")
    np.savez(LOCAL / f"{key}_{tag}_val.npz", digest=digest, **data)
    print("complete", key, tag, len(data), round(time.monotonic() - start, 1), flush=True)


def options():
    import argparse

    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("keys", nargs="+", choices=("scrfd10", "scrfd34"))
    p.add_argument("--tag", choices=("folded", "margin", "center", "directional"), default="folded")
    return p.parse_args()


if __name__ == "__main__":
    args = options()
    for key in args.keys:
        collect(key, args.tag)
