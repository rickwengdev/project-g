"""Frozen original release predictions on public WIDER validation. Never a blind set."""

import json
import sys
from pathlib import Path

import numpy as np
import onnxruntime as ort

from engine import nms
from experiments.colab.benchmark import wider_images
from experiments.frontier.wider_ap import LEVELS, annotations, evaluate, flags
from experiments.l4.common import finish
from experiments.single.dataset import VAL

from . import six, yv2
from .audit import DATA, OUT, digest

APIS = {"m6s": six, "yv2": yv2}


def raw_file(key):
    return DATA / (key + "_public_raw.npz")


def report_path(key):
    return OUT / (key + "_public.json")


def capture(key):
    api = APIS[key]
    dest = raw_file(key)
    if dest.exists():
        if digest(dest) != dest.with_suffix(".sha256").read_text().strip():
            raise ValueError("Changed predictions")
        return
    detect = api.capture(key, True)
    rows = []
    names = []
    for i, (name, image) in enumerate(wider_images()):
        x = detect(image)
        if x.ndim != 2 or not np.isfinite(x).all() or np.any(x[:, 4] <= 0.005):
            raise ValueError(name)
        names.append(name)
        rows.append(x)
        if i % 400 == 0:
            print(key, i, sum(map(len, rows)), flush=True)
    if len(names) != 3226 or len(set(names)) != 3226:
        raise ValueError("WIDER incomplete")
    tmp = dest.with_suffix(".partial")
    with tmp.open("wb") as f:
        np.savez(f, names=names, raw=np.concatenate(rows), counts=list(map(len, rows)))
    tmp.replace(dest)
    dest.with_suffix(".sha256").write_text(digest(dest) + "\n")


def read(key):
    path = raw_file(key)
    if digest(path) != path.with_suffix(".sha256").read_text().strip():
        raise ValueError("Changed predictions")
    with np.load(path, allow_pickle=False) as f:
        ids = f["names"].tolist()
        arr = f["raw"]
        n = f["counts"]
    if len(ids) != 3226 or n.sum() != len(arr) or set(ids) != set(annotations()):
        raise ValueError("Incomplete")
    return dict(zip(ids, np.split(arr, n[:-1].cumsum()), strict=True))


def post(raw, cut):
    a = raw[raw[:, 4] > cut, :6]
    if cut < 0.05 and len(a) < 48:
        # finish() delegates this case to an OpenCV path hard-coded to .05.
        # Override only the exploratory admission threshold. Same NMS IoU.
        v = np.zeros((len(a), 15), "f")
        v[:, :4] = a[:, :4]
        v[:, 14] = a[:, 4]
        return nms(v, cut)[:, [0, 1, 2, 3, -1]]
    return finish(a)[:, :5]


def display(pred):
    tp = np.zeros(3, int)
    fp = np.zeros(3, int)
    for k, (b, mask) in annotations().items():
        p = pred[k]
        p = p[p[:, 4] >= 0.5]
        if not len(p) or not len(b):
            continue
        include, matched = flags(p, b, mask)
        tp += matched.sum(0)
        fp += include.sum(0) - matched.sum(0)
    return {k: {"tp50": int(tp[i]), "fp50": int(fp[i])} for i, k in enumerate(LEVELS)}


def summarize(key):
    raw = read(key)
    api = APIS[key]
    src = api.source(key)
    m = api.inspect(src)
    result = {
        "key": key,
        "backend": "Core ML ALL with CPU fallback",
        "ort_version": ort.__version__,
        "wider_val_sha256": digest(VAL),
        "raw_sha256": digest(raw_file(key)),
        "model": m,
        "url": api.URL[key],
        "model_sha256": digest(src),
        "adapter_sha256": digest(Path(api.__file__)),
        "script_sha256": digest(Path(__file__)),
        "images": len(raw),
        "shape": list(next(iter(raw.values())).shape[1:]),
        "settings": "Single 640 square. Pre-NMS top 5000, greedy NMS IoU=.4, post-NMS top 750. Display threshold >=.5. Primary score>.05, exploratory >.005.",
    }
    for label, cut in [("nominal", 0.05), ("exploratory", 0.005)]:
        pred = {k: post(p, cut) for k, p in raw.items()}
        r = {
            "cutoff": cut,
            "uncapped": sum(int((p[:, 4] > cut).sum()) for p in raw.values()),
            "post_nms": sum(map(len, pred.values())),
            "AP50": evaluate(pred),
            "AP75": evaluate(pred, min_iou=0.75),
            "display": display(pred),
        }
        result[label] = r
        print(key, label, r, flush=True)
    report_path(key).write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    for name in sys.argv[1:]:
        capture(name)
        summarize(name)
