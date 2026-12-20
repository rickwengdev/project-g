"""Reproducible four-view bank, on public training frames or a separately gated panel."""

import json
import sys
from time import perf_counter
from zipfile import ZipFile

import numpy as np

from dataset import decode
from experiments.frontier.collect import Detector
from experiments.single.dataset import TRAIN, labels

from .. import deploy, models
from ..common import OUT, ROOT, digest, save
from . import compare, warm

WORK = ROOT / "explore/four"
REPORT = OUT / "explore/four"
VIEWS = warm.VIEWS["quartet"]


def train_lists():
    source = json.loads((ROOT / "scratch" / "labels.json").read_text())
    choose = np.random.default_rng(52431).permutation(sorted(source["fit"])).tolist()
    return {"train": choose[:2048], "check": choose[2048:2560]}


def load_images(part):
    if part not in ("train", "check"):
        raise ValueError("Use an independent gate for evaluations")
    with ZipFile(TRAIN) as z:
        for key in train_lists()[part]:
            yield key, decode(z.read("WIDER_train/images/" + key))


def truth(part):
    allboxes = labels()
    table = {}
    for k in train_lists()[part]:
        a = allboxes[k]
        mask = (a[:, 2:4] > 0).all(1)
        b = a[mask].astype("d")
        table[k] = (b[:, :4], b[:, 4] == 0)
    return table


def detector(name, coreml):
    model, edge = warm.SOURCES[name]
    if model == "y7":
        return deploy.detector("y7", "base", coreml)
    net = Detector(model, edge, coreml)

    def predict(im):
        return net(im)[:, [0, 1, 2, 3, -1]]

    return predict


def file(name, part):
    return WORK / f"{name}_{part}.npz"


def list_digest(part):
    import hashlib

    return hashlib.sha256("\n".join(train_lists()[part]).encode()).hexdigest()


def verify(name, part):
    p = file(name, part)
    report = REPORT / (p.stem + ".json")
    if not report.is_file():
        return False
    r = json.loads(report.read_text())
    return (
        r["ids"] == list_digest(part)
        and r["predictions"] == digest(p)
        and r["model"] == digest(models.FILES[warm.SOURCES[name][0]])
    )


def lookup(name, part):
    if not verify(name, part):
        raise ValueError(("Missing calibration cache", name, part))
    p = file(name, part)
    with np.load(p) as z:
        shape = dict(zip(z["keys"].tolist(), z["wh"].tolist(), strict=True))
    return compare.read(p), shape


def collect(name, coreml=True):
    net = detector(name, coreml)
    for part in ["check", "train"]:
        p = file(name, part)
        if p.exists():
            if not verify(name, part):
                raise ValueError("Stale acquisition artifact")
            continue
        start = perf_counter()
        output = {}
        sizes = []
        for k, img in load_images(part):
            sizes.append(img.shape[1::-1])
            a = net(img)
            if (
                a.shape[1] != 5
                or not np.isfinite(a).all()
                or np.any(np.diff(a[:, 4]) > 0)
            ):
                raise ValueError("Prediction shape or score order")
            output[k] = a
            if len(output) % 256 == 0:
                print(
                    name,
                    part,
                    len(output),
                    round(perf_counter() - start, 2),
                    flush=True,
                )
        p.parent.mkdir(parents=True, exist_ok=True)
        with p.with_suffix(".tmp").open("wb") as f:
            np.savez_compressed(
                f,
                keys=list(output),
                wh=sizes,
                pred=np.concatenate(list(output.values())),
                counts=list(map(len, output.values())),
            )
        p.with_suffix(".tmp").replace(p)
        report = {
            "ids": list_digest(part),
            "model": digest(models.FILES[warm.SOURCES[name][0]]),
            "predictions": digest(p),
            "frames": len(output),
            "rows": sum(map(len, output.values())),
            "seconds": perf_counter() - start,
            "coreml": coreml,
            "monitored": part == "check",
        }
        save(REPORT / (p.stem + ".json"), report)


def stream(part, views=VIEWS):
    shape, src = None, {}
    for name in views:
        src[name], wh = lookup(name, part)
        if shape is not None and shape != wh:
            raise ValueError("Wrong frame dimensions")
        shape = wh
    for k, wh in shape.items():
        yield k, wh, warm.bank(src, views, k, wh)


if __name__ == "__main__":
    for view in sys.argv[1:] or VIEWS:
        collect(view)
