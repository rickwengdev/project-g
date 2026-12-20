"""Four-parameter, train-only global alignment control for the stage audit.

This is a control in the spirit of box-alignment literature, not a claimed
reproduction of the ECCV 2014 optimizer or its matching procedure.
"""

from __future__ import annotations

import numpy as np
from scipy.optimize import minimize

from experiments.frontier.wider_ap import evaluate

from ..common import digest, save
from . import compare, local, one, pool, warm
from . import evaluate as study
from .attribution import continuous


def reproject(p, wh, actual):
    q = p.copy()
    if actual:
        w, h = wh
        r = 640 / max(w, h)
        q[:, :4] = p[:, :4].astype("d") * np.array(
            [r * w / max(1, round(w * r)), r * h / max(1, round(h * r))] * 2
        )
    return q


def transform(p, theta):
    x, y, lw, lh = theta
    q = p.copy()
    wh = p[:, 2:4].astype("d") * np.exp([lw, lh])
    q[:, :2] = p[:, :2].astype("d") + [x, y] + 0.5 * (p[:, 2:4] - wh)
    q[:, 2:4] = wh
    return q


def pairs(actual):
    original, shape = local.lookup("y7", "train")
    annotations = local.truth("train")
    pt = []
    for k, p in original.items():
        b, valid = annotations[k]
        if not len(p) or not len(b):
            continue
        overlap = pool.iou(p, b)
        j = overlap.argmax(1)
        ok = np.flatnonzero((overlap.max(1) >= 0.4) & (p[:, 4] >= 0.35) & valid[j])
        ok = ok[np.unique(j[ok], return_index=True)[1]]
        if len(ok):
            pt.append(
                np.column_stack([reproject(p[ok], shape[k], actual)[:, :4], b[j[ok]]])
            )
    rows = np.concatenate(pt).astype("d")
    if len(rows) != 19691:
        raise ValueError("Different fit support")
    return rows[:, :4], rows[:, 4:]


def objective(theta, p, b):
    q = transform(p, theta)
    lo = np.maximum(q[:, :2], b[:, :2])
    hi = np.minimum(q[:, :2] + q[:, 2:] + 1, b[:, :2] + b[:, 2:] + 1)
    inter = np.maximum(hi - lo, 0).prod(1)
    return 1.0 - np.mean(
        inter / ((q[:, 2:] + 1).prod(1) + (b[:, 2:] + 1).prod(1) - inter)
    )


def fit(actual):
    p, b = pairs(actual)
    delta = np.median(b[:, :2] - p[:, :2] + 0.5 * (b[:, 2:] - p[:, 2:]), axis=0)
    r = minimize(
        objective,
        np.r_[delta, 0.0, 0.0],
        args=(p, b),
        method="Powell",
        options={"xtol": 1.0e-7, "ftol": 1.0e-10},
    )
    if not r.success or not np.isfinite(r.x).all():
        raise ValueError("Global alignment did not converge")
    return {
        "matches": len(p),
        "dx_dy_logw_logh": r.x.tolist(),
        "mean_train_iou": float(1 - r.fun),
    }


def run():
    fits = {k: fit(v) for k, v in [("nominal", False), ("actual", True)]}
    meta, net = study.params("single01")
    src = warm.read("y7")
    shape = warm.shapes()
    for key, record in fits.items():
        a = {}
        b = {}
        for name, p in src.items():
            w, h = shape[name]
            boxes = reproject(p, (w, h), key == "actual")
            a[name] = transform(boxes, record["dx_dy_logw_logh"])
            b[name] = one.predict(boxes, w, h, net)["learned"]
            np.testing.assert_array_equal(a[name][:, 4], b[name][:, 4])
        u, v = one.sample(a), one.sample(b)
        record["global"] = {str(c): evaluate(a, min_iou=c / 100) for c in (50, 75)}
        record["global"]["continuous75"] = continuous(a)
        record["learned_minus_global_pp"] = {c: compare.compare(v[c], u[c]) for c in u}
        print(
            key,
            record["dx_dy_logw_logh"],
            [r["hard"] for r in record["global"].values()],
            flush=True,
        )
    save(
        study.REPORT / "global_control.json",
        {
            "study": "Post-hoc global shift and independent width/height scale maximizing mean inclusive IoU, re-fitted separately on the same 19,691 train-only matches. Not an exact reproduction of Mathias et al. Frozen neural comparator, no validation selection. 4,000 paired event draws, fixed bins.",
            "code": digest(__file__),
            "network": meta["sha256"],
            "results": fits,
        },
    )


if __name__ == "__main__":
    run()
