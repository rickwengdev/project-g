"""Post-hoc fixed-proposal localization robustness. Not used for fitting or selection."""

import sys
from collections import Counter
from time import sleep

import numpy as np

from experiments.l4.common import ZERO, finish, save
from experiments.robust.data import digest

from .build import verify
from .capture import dest, load
from .core import DIRECT, FILES, LOCK, OUT, replay
from .panels import SPLITS, ground_truth


def iou(a, b):
    """Last axis contains (left, top, right, bottom), half-open."""
    inter = np.maximum(
        np.minimum(a[..., 2:], b[..., 2:]) - np.maximum(a[..., :2], b[..., :2]), 0
    ).prod(-1)
    return inter / (
        (a[..., 2:] - a[..., :2]).prod(-1) + (b[..., 2:] - b[..., :2]).prod(-1) - inter
    ).clip(1.0e-12)


def witness(a, b, threshold):
    """A tight counterexample for one distinct, unclipped pair of continuous boxes."""
    a = np.asarray(a, "d")
    b = np.asarray(b, "d")
    extent = a[2:] - a[:2]
    if not (
        0 < threshold < 1 and min(extent) > 0 and min(b[2:] - b[:2]) > 0
    ) or np.array_equal(a, b):
        raise ValueError(
            "Distinct positive rectangles and a strictly interior threshold required"
        )
    mid = (a[:2] + a[2:]) / 2
    half = extent / (2 * np.sqrt(threshold))
    # Include both constructions: FP64 translations of the same rectangle
    # can make its computed area one ulp smaller and fool a strict area test.
    candidates = [np.r_[mid - half, mid + half]]
    for axis in (0, 1):
        left, right = a.copy(), a.copy()
        left[axis + 2] = a[axis] + extent[axis] * threshold
        right[axis] = a[axis + 2] - extent[axis] * threshold
        candidates.extend((left, right))
    options = np.asarray(candidates)
    return options[np.argmin(iou(b, options))]


def boxes(raw):
    x = raw[:, :4].astype("d")
    x[:, 2:] += x[:, :2] + 1
    return x


def assess(k, s, gt, settings):
    cache, _, _ = load(k, s)
    stats = {v: Counter() for v in DIRECT}
    maxima = {v: -np.inf for v in DIRECT}
    for name, x in cache.items():
        truth, valid = gt[name]
        if not len(truth):
            continue
        pre = replay(k, x, ZERO)
        if not len(pre):
            continue
        marked = pre.copy()
        marked[:, 5] = np.arange(len(pre))
        retained = finish(marked)
        ids = retained[retained[:, 4] >= 0.5, 5].astype(int)
        if not len(ids):
            continue
        ref = boxes(pre[ids])
        candidates = boxes(truth)
        overlap = iou(ref[:, None, :], candidates[None])
        idx = np.argmax(overlap, axis=1)
        score = overlap[np.arange(len(ref)), idx]
        keep = valid[idx] & (score >= 0.30)
        if not keep.any():
            continue
        a, b, old = ref[keep], candidates[idx[keep]], score[keep]
        for label in DIRECT:
            t = np.array(settings[label])
            t[:, 4] = 0
            q = replay(k, x, t)
            if len(q) != len(pre):
                raise ValueError("Geometry-only raw membership changed")
            after = boxes(q[ids[keep]])
            if (after[:, 2:] <= after[:, :2]).any():
                raise ValueError("Non-positive area")
            bound = 1 - iou(a, after)
            new = iou(after, b)
            excess = np.abs(new - old) - bound
            maxima[label] = max(maxima[label], float(np.max(excess)))
            if maxima[label] > 1.0e-10:
                raise ValueError("Triangle inequality")
            z = stats[label]
            z["pairs"] += len(a)
            z["sum_jaccard_distance"] += float(bound.sum())
            for v in (0.5, 0.75):
                suffix = str(int(v * 100))
                outside = np.abs(old - v) > bound + 1.0e-12
                if (((old >= v) != (new >= v)) & outside).any():
                    raise ValueError("Unexpected flip")
                z["stable_bound_" + suffix] += int(outside.sum())
                z["gain_" + suffix] += int(((old < v) & (new >= v)).sum())
                z["loss_" + suffix] += int(((old >= v) & (new < v)).sum())
    for label, r in stats.items():
        r["max_excess"] = maxima[label] if r["pairs"] else None
    return stats


def run(wait):
    state = verify()
    gt = {s: ground_truth(s) for s in SPLITS}
    pending = {(k, s) for k in FILES for s in SPLITS}
    tables = {s: {} for s in SPLITS}
    while pending:
        ready = [
            (k, s) for k, s in sorted(pending) if dest(k, s).with_suffix(".ok").exists()
        ]
        if not ready:
            if not wait:
                raise FileNotFoundError(pending)
            sleep(6)
            continue
        for k, s in ready:
            tables[s][k] = assess(k, s, gt[s], state["models"][k]["parameters"])
            pending.remove((k, s))
            print(s, k, len(pending), flush=True)
    save(OUT / "ambiguity.json", {"lock": digest(LOCK), "model_panels": tables})


if __name__ == "__main__":
    run("--wait" in sys.argv)
