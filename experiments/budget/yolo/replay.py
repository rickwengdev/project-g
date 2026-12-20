"""Replay this model's exact postprocessing on captured cells for development sweeps."""

import pickle
from functools import lru_cache

import numpy as np
from scipy.special import expit

from experiments.direction.base import digest
from experiments.direction.metrics import PROXIES, external_sample
from experiments.direction.rivals import ANCHORS
from experiments.robust.data import truth
from silicon import indexed_nms

from .capture import CUT
from .common import ORIG, PANELS, ROOT

ZERO = np.zeros((3, 19, 18), "f")


@lru_cache(maxsize=8)
def read(name, domain, part):
    if domain not in PANELS or part not in ("fit", "dev"):
        raise ValueError("Development images only")
    path = ORIG if name == "yolo5m" else ROOT / (name + ".onnx")
    with (ROOT / f"{name}_{domain}_{part}.pkl").open("rb") as f:
        sha, cut, cache = pickle.load(f)
    gt = truth(domain, part)
    if sha != digest(path) or cut != CUT or set(gt) != set(cache):
        raise ValueError("Invalid or stale capture")
    return cache, gt


def level(rows, lvl, delta=None, cut=-2.945):
    xy, z = rows
    if delta is not None:
        z = z + z @ delta[:-1] + delta[-1]
    # Keep the anchor-major order used by np.nonzero in rivals.candidates.
    a, i = np.nonzero(z[:, 4::6].T > cut)
    logits = z.reshape(-1, 3, 6)[i, a]
    v = expit(logits)
    scores = v[:, 4] * v[:, 5]
    stride = 8 << lvl
    center = (2 * v[:, :2] - 0.5 + xy[i]) * stride
    size = (2 * v[:, 2:4]) ** 2 * ANCHORS[lvl, a]
    return np.column_stack((center, size, scores)).astype("f"), a, i


def predict(scale, rows, delta=None):
    r, x, y = scale
    parts = [level(item, lvl, None if delta is None else delta[lvl])[0] for lvl, item in enumerate(rows)]
    det = np.vstack(parts)
    det = det[det[:, 4] > 0.05]
    if len(det) > 5000:
        det = det[np.argsort(-det[:, 4], kind="stable")[:5000]]
    boxes = np.zeros((len(det), 15), "f")
    boxes[:, :2] = det[:, :2] - 0.5 * det[:, 2:4]
    boxes[:, 2:4] = det[:, 2:4]
    boxes[:, -1] = det[:, 4]
    keep = indexed_nms(boxes, 640)[:750]
    keep[:, :2] -= (x, y)
    keep[:, :4] /= r
    return keep[:, [0, 1, 2, 3, -1]].copy()


def evaluate(name, domain, delta=None):
    cache, gt = read(name, domain, "dev")
    preds = {k: predict(*v, delta) for k, v in cache.items()}
    aps = external_sample(preds, gt, {k: 0 for k in gt}, np.ones((40, 1)))[0]
    empty = [k for k, (g, v) in gt.items() if not len(g)]
    return dict(zip(PROXIES, aps.tolist(), strict=True)) | {
        "images": len(gt),
        "empty": len(empty),
        "empty_fp50": sum(int((preds[k][:, 4] >= 0.5).any()) for k in empty),
    }


def report(name, delta=None):
    scores = {domain: evaluate(name, domain, delta) for domain in PANELS}
    print(
        name,
        *[[round(s[k] * 100, 4) for k in PROXIES] + [s["empty_fp50"]] for s in scores.values()],
        flush=True,
    )
    return scores


if __name__ == "__main__":
    import sys

    for name in sys.argv[1:]:
        report(name)
