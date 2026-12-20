"""Predict every frozen model on both panels before reading their boxes for scoring."""

import json

import numpy as np

from experiments.direction.followup import detector

from .data import ROOT, digest
from .evaluate import summarize
from .infer import direct, images, store
from .lock import verify
from .replay import collect


def prior(split):
    net = detector("balanced")
    result = {}
    for name, im in images(split):
        out = net(im)
        if not np.isfinite(out).all():
            raise ValueError("Bad previous predictions")
        result[name] = out[:, [0, 1, 2, 3, -1]].copy()
    store(split, "balanced", result)


def finished(split, key, manifest):
    index = ROOT / f"{split}_{key}.done"
    if not index.exists():
        return False
    data = json.loads(index.read_text())
    if data["manifest"] != manifest:
        raise ValueError("Stale holdout run")
    return all(digest(ROOT / name) == h for name, h in data["outputs"].items())


def run():
    manifest = verify()
    for split in ("oi", "ufdd"):
        for key in ("robust", "motion", "balanced", "yolo5m", "yolo11m", "arms"):
            if finished(split, key, manifest):
                continue
            print("running", split, key, flush=True)
            if key == "arms":
                collect(split)
            elif key == "balanced":
                prior(split)
            else:
                direct(split, key)
            pattern = "arm_*" if key == "arms" else key
            files = {p.name: digest(p) for p in ROOT.glob(f"{split}_{pattern}.npz")}
            if not files:
                raise ValueError("No output")
            (ROOT / f"{split}_{key}.done").write_text(
                json.dumps({"manifest": manifest, "outputs": files})
            )
    if verify() != manifest:
        raise ValueError("Experiment changed")
    for split in ("oi", "ufdd"):
        summarize(split)


if __name__ == "__main__":
    run()
