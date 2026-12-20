"""Deploy the pinned checkpoints. Capture predictions without loading any labels."""

import argparse
import json
from pathlib import Path
from time import perf_counter

import numpy as np

from experiments.colab.benchmark import wider_images
from experiments.direction.rivals import Rival
from experiments.frontier.collect import Detector
from experiments.frontier.runtime import Session
from experiments.robust.data import OLD, digest
from .panels import ROOT, images

HERE = Path(__file__).resolve().parent
PROJECT = HERE.parents[1]
OUT = PROJECT / "reports/budget"
PLAN = json.loads((HERE / "protocol.json").read_text())
LOCK = OUT / "freeze.json"
ARMS = tuple(PLAN["candidates"])
REFS = tuple(PLAN["references"])
PARENTS = dict(yolo="yolo5m", light="scrfd10", other="yolo11s", compact="motion")
MODELS = {
    **{k: ROOT / k / "candidate.onnx" for k in ARMS},
    "yolo5m": OLD / "yolo5m.onnx",
    "yolo11m": OLD / "yolo11m.onnx",
    "motion": ROOT.parent / "robust/motion.onnx",
    "scrfd10": ROOT.parent / "frontier/scrfd10.onnx",
    "yolo11s": ROOT / "other/yolo11s.onnx",
    "pruned": ROOT / "yolo/pruned.onnx",
    "geometry": ROOT / "yolo/geometry_only.onnx",
    "temperature": ROOT / "yolo/temperature_only.onnx",
}
SPLITS = ("wider", "oi", "ufdd")
CACHED = (*REFS, "scrfd10")


class Yolo(Rival):
    def __init__(self, path, coreml):
        self.net = Session("face", 640, coreml, file=path)


def detector(key, coreml=True):
    path = MODELS[key]
    if (
        LOCK.is_file()
        and digest(path) != json.loads(LOCK.read_text())["cost"][key]["sha256"]
    ):
        raise ValueError("Weights changed")
    if key in ("compact", "motion"):
        return Detector("scrfd34plain", 640, coreml, file=path)
    if key in ("light", "scrfd10"):
        return Detector("scrfd10", 640, coreml, file=path)
    return Yolo(path, coreml)


def paths(split, key):
    f = ROOT / f"{split}_{key}.npz"
    return f, f.with_suffix(".receipt")


def capture(key, splits):
    if any(s != "wider" for s in splits):
        from .study import verify

        verify()
    sha = digest(MODELS[key])
    net = detector(key)
    for s in splits:
        if s == "wider" and key in CACHED:
            continue
        f, r = paths(s, key)
        if r.exists():
            if r.read_text() != sha + " " + digest(f):
                raise ValueError(f"Stale {f}")
            continue
        stream = wider_images() if s == "wider" else images(s)
        start = perf_counter()
        rows = {}
        for i, (name, img) in enumerate(stream):
            pred = net(img)
            if (
                pred.ndim != 2
                or pred.shape[1] != 15
                or not np.isfinite(pred).all()
                or np.any(np.diff(pred[:, -1]) > 0)
            ):
                raise ValueError(name)
            rows[name] = pred[:, [0, 1, 2, 3, -1]].copy()
            if i % 800 == 0:
                print(key, s, i, round(perf_counter() - start, 2), flush=True)
        if len(rows) != (3226 if s == "wider" else 512) or digest(MODELS[key]) != sha:
            raise ValueError("Incomplete or changed model")
        np.savez(f, **rows)
        r.write_text(sha + " " + digest(f))
        print("done", key, s, len(rows), round(perf_counter() - start, 2), flush=True)


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("models", nargs="+", choices=tuple(MODELS))
    cli.add_argument("--splits", nargs="+", choices=SPLITS, default=SPLITS)
    args = cli.parse_args()
    for k in args.models:
        capture(k, args.splits)
