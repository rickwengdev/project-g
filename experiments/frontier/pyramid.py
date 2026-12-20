"""Parameter-free box voting and ranked evidence fusion for validation and local use."""

import json

import numpy as np

from silicon import indexed_nms
from wider import overlap

from .assets import OUT
from .collect import TOP, Detector
from .wider_ap import cached, evaluate

# Matched-cost controls and explicit extra-pass variants, never fit to WIDER labels.
MODES = {
    "two_scales": ("scrfd10_640", "scrfd10_1280"),
    "precision": ("scrfd10_640", "scrfd10_1280", "scrfd05_1920"),
    "equal_size": ("scrfd10_640", "scrfd34_640", "retina50_640"),
    "large_pair": ("scrfd34_640", "scrfd10_1280"),
    "ensemble": ("scrfd34_640", "retina50_640", "scrfd10_640", "scrfd10_1280", "scrfd05_1920"),
}


def vote(views, boost=True):
    """One output per greedy seed. Each proposal belongs to at most one cluster."""
    joined = np.concatenate(views)
    if not len(joined):
        return joined
    source = np.repeat(np.arange(len(views)), [len(v) for v in views])
    full = np.zeros((len(joined), 15), "f")
    full[:, :4] = joined[:, :4]
    full[:, 14] = joined[:, -1]
    full[:, 4] = np.arange(len(full))
    extent = max(1.0, float((full[:, :2] + full[:, 2:4]).max()))
    seeds = indexed_nms(full, extent)[:TOP, 4].astype(int)
    centers = joined[seeds]
    ids = np.full(len(joined), -1, int)
    for start in range(0, len(joined), 256):
        sim = overlap(joined[start : start + 256], centers)
        ids[start : start + len(sim)] = np.where(sim.max(1) >= 0.45, sim.argmax(1), -1)
    ids[seeds] = np.arange(len(seeds))
    sel = ids >= 0
    c = ids[sel]
    weights = joined[sel, -1].astype("d") ** 2
    sums = np.bincount(c, weights)
    result = centers.copy()
    for j in range(joined.shape[1] - 1):
        result[:, j] = np.bincount(c, weights * joined[sel, j]) / sums
    if boost and len(views) > 1:
        # Only independently surviving scale/model passes get an agreement bonus.
        evidence = np.zeros((len(centers), len(views)), "f")
        np.maximum.at(evidence, (c, source[sel]), joined[sel, -1])
        best = evidence.max(1)
        support = evidence.sum(1) - best
        result[:, -1] = best + (1 - best) * (-np.expm1(-0.65 * support))
    return result[np.argsort(-result[:, -1], kind="stable")]


class Pyramid:
    def __init__(self, mode="precision", coreml=True, threshold=0.5):
        self.threshold = threshold
        self.models = [
            Detector(name, int(size), coreml) for name, size in (key.split("_") for key in MODES[mode])
        ]

    def __call__(self, image):
        r = vote([det(image) for det in self.models])
        return r[r[:, -1] >= self.threshold]


def score(mode):
    sources = [cached(key) for key in MODES[mode]]
    results = {name: vote([s[name] for s in sources]) for name in sources[0]}
    report = evaluate(results)
    if mode == "precision":
        # Keep the same boxes but use plain maximum score to isolate ranking.
        control = {name: vote([s[name] for s in sources], boost=False) for name in sources[0]}
        report["no_agreement_bonus"] = evaluate(control)
    report["views"] = list(MODES[mode])
    print(mode, report, flush=True)
    (OUT / (mode + ".json")).write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    import sys

    for name in sys.argv[1:] or MODES:
        score(name)
