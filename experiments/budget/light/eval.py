"""Score frozen outputs with common decoder and unmodified development evaluator."""

from functools import lru_cache

import numpy as np

from experiments.direction.metrics import external_sample
from experiments.robust.data import truth
from experiments.single.head import LEVEL, decode, features, layout, load_graph

from .cache import KEY, load

DOMAINS = ("wider", "ufdd")
_, SCALES = layout(load_graph(KEY))


@lru_cache(maxsize=2)
def dev(domain):
    data = list(load(domain, "dev"))
    x = truth(domain, "dev")
    ids = np.concatenate([row[3] for row in data])
    raw = np.vstack([row[2] for row in data])
    levels = LEVEL[ids]
    feat = features(raw, levels, SCALES)
    ranges = []
    for i, (name, roi, r, idx) in enumerate(data):
        start = 0 if i == 0 else ranges[-1][2].stop
        ranges.append((name, roi, slice(start, start + len(r)), idx))
    return x, raw, feat, levels, ranges


def mapped(domain, op):
    _, raw, feat, levels, _ = dev(domain)
    result = raw.copy()
    for l in range(3):
        take = levels == l
        result[take, 2:10] = (feat[take] @ op[l, :, 2:10]) * SCALES[l]
    return result


def score(domain, raw):
    gt, _, _, _, ranges = dev(domain)
    preds = {name: decode(raw[sl], idx, roi) for name, roi, sl, idx in ranges}
    return external_sample(preds, gt, dict.fromkeys(gt, 0), np.ones((40, 1)))[0] * 100


def criterion(diff):
    w = diff[0, 1:]
    u = diff[1, 0]
    return float(0.5 * w.mean() + 0.5 * w[2] + 0.25 * u + min(0.0, u) + min(0.0, w.min()))


def compare(arms):
    output = {}
    for label, op in arms.items():
        ap = np.stack([score(d, mapped(d, op)) for d in DOMAINS])
        if not output:
            baseline = ap
            print("stock\n", ap, flush=True)
        delta = ap - baseline
        objective = criterion(delta)
        output[label] = {"ap_percent": ap.tolist(), "pp": delta.tolist(), "objective": objective}
        print(label, np.round(delta.ravel(), 3), round(objective, 4), flush=True)
    return output
