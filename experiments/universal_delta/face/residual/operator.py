"""Post-NMS geometry and ordering ablations, with separate calibration and selection."""

from __future__ import annotations

import hashlib
from time import perf_counter

import numpy as np
from scipy.optimize import minimize
from scipy.special import expit, logit

from experiments.selective.delta.fit import displacement
from experiments.selective.public import pg_metrics as pg
from experiments.single.dataset import labels

from ... import solver
from ...common import digest, read, save
from .. import calibrate as cal
from . import capture

REPORT = capture.REPORT
PLAN = cal.HERE / "face/residual/plan.json"
LOCK = REPORT / "fit.json"
STEPS = (0.0, 0.25, 0.5, 1.0)
N = 224


def features(p, ratio):
    u = p.astype("d")
    w = u[:, 2].clip(2)
    h = u[:, 3].clip(2)
    a = np.clip(np.log((w + 1) / (h + 1)) + 0.25, -0.65, 0.65) * 2.0
    t = (np.log2(np.sqrt(w * h) * ratio / 32) * 0.5).clip(-1.8, 1.8)
    q = (u[:, 4] - 0.4) * 2.0
    inv = (16.0 / np.sqrt(w * h)).clip(0.0, 3.0)
    inv_canvas = (12.0 / (np.sqrt(w * h) * ratio)).clip(0.0, 3.0)
    x = np.clip((u[:, 0] + w * 0.5) * ratio / 320.0 - 1.0, -1.0, 1.0)
    y = np.clip((u[:, 1] + h * 0.5) * ratio / 320.0 - 1.0, -1.0, 1.0)
    return np.column_stack(
        [
            np.ones(len(p)),
            inv,
            inv_canvas,
            t,
            t**2,
            q,
            q * q,
            a,
            a * a,
            t * q,
            a * t,
            a * q,
            x,
            y,
            (u[:, 0] <= 1).astype(float),
            (u[:, 1] <= 1).astype(float),
        ]
    )


def matches(p, target):
    b, flags = target
    valid = b[flags[:, 2]]
    if not len(p) or not len(valid):
        return np.empty(0, int), np.empty((0, 4))
    lo = np.maximum(p[:, None, :2], valid[None, :, :2])
    hi = np.minimum(
        (p[:, :2] + p[:, 2:4])[:, None], (valid[:, :2] + valid[:, 2:4])[None]
    )
    inter = np.maximum(0, hi - lo).prod(2)
    iou = inter / (
        p[:, 2:4].prod(1)[:, None] + valid[:, 2:4].prod(1)[None] - inter
    ).clip(1.0e-8)
    other = iou.argmax(1)
    keep = np.flatnonzero(
        (iou[np.arange(len(p)), other] >= 0.35)
        & (iou.argmax(0)[other] == np.arange(len(p)))
        & (p[:, 4] >= 0.1)
    )
    u = p[keep].astype("d")
    e = displacement(u, valid[other[keep]])
    e[:, :2] /= u[:, 2:4]
    return keep, e.clip(-0.25, 0.25)


def train_data(p, gt, ratios):
    X, E, I, S, Z, Y, W = [], [], [], [], [], [], []
    for name, t in p.items():
        design = features(t, ratios[name])
        kept, err = matches(t, gt[name])
        fold = (
            int.from_bytes(
                hashlib.sha256(name.split("/")[0].encode()).digest()[:4], "big"
            )
            % 4
        )
        X.append(design[kept])
        E.append(err)
        I.extend([fold] * len(kept))
        valid = pg.matrix(pg.marks(t, gt[name])[:, 0])
        use = valid[:, 2]
        S.append(design[use])
        Z.append(logit(t[use, 4].astype("d").clip(1.0e-5, 0.99999)))
        Y.append(valid[use, 5].astype("d"))
        W.append(np.full(int(use.sum()), 1.0 / np.sqrt(max(1, int(use.sum())))))
    x, e, z, g = np.vstack(X), np.vstack(E), np.concatenate(Z), np.asarray(I)
    groups = np.unique(g)
    if len(groups) != 4:
        raise ArithmeticError("Need four event folds")
    h, b = solver.moments(
        [x[g == i] for i in groups], [e[g == i] for i in groups], damping=0.02
    )
    joint = solver.solve(h, b)
    j, k = solver.moments([x], [e], damping=0.02)
    constant = np.zeros_like(b[0])
    constant[0] = np.median(e, axis=0)
    geom = {
        "median": constant,
        "pooled": solver.reference(j, k),
        "mean": solver.reference(h, b),
        "joint": joint.delta,
    }
    s, y, w = np.vstack(S), np.concatenate(Y), np.concatenate(W)
    w = w / w.mean()

    def objective(v):
        a = z + s @ v
        reg = 0.005
        return float(
            np.mean(w * (np.logaddexp(0.0, a) - y * a)) + 0.5 * reg * (v @ v)
        ), s.T @ (w * (expit(a) - y)) / len(y) + reg * v

    fit = minimize(
        objective,
        np.zeros(s.shape[1]),
        method="L-BFGS-B",
        jac=True,
        options={"ftol": 1.0e-14, "maxiter": 300},
    )
    if not fit.success:
        raise ArithmeticError("Unresolved ranking residual")
    return {
        "geometry": {k: v.tolist() for k, v in geom.items()},
        "ranking": fit.x.tolist(),
        "certificate": joint.audit(),
        "geometry_count": len(e),
        "probability_count": len(y),
        "group_counts": np.bincount(g).tolist(),
    }


def apply(
    p, ratio, config, method="mean", level=0.0, confidence=0.0, *, preserve=False
):
    if not len(p) or (not level and not confidence):
        return p
    z = p.copy()
    x = features(p, ratio)
    if level:
        d = np.clip(level * (x @ np.asarray(config["geometry"][method])), -0.12, 0.12)
        wh = p[:, 2:4].astype("d")
        new = wh * np.exp(d[:, 2:])
        z[:, :2] = p[:, :2].astype("d") + wh * d[:, :2] + 0.5 * (wh - new)
        z[:, 2:4] = new
    if confidence:
        logits = logit(p[:, 4].astype("d").clip(1.0e-6, 0.999999))
        value = logits + confidence * (x @ np.asarray(config["ranking"])).clip(
            -2.0, 2.0
        )
        order = np.argsort(-value, kind="stable")
        z = z[order]
        if preserve:
            z[:, 4] = p[:, 4]
        else:
            z[:, 4] = expit(value[order]).clip(0.0500001, 0.999999)
    return z


def transform(rows, ratios, record, action):
    return {k: apply(x, ratios[k], record, **action) for k, x in rows.items()}


def metric(rows, gt):
    ev, _ = pg.evidence(
        list(rows.values()), [gt[k] for k in rows], list(map(len, rows.values()))
    )
    counts = np.stack([gt[k][1].sum(0) for k in rows])
    v = pg.summarize(ev, counts)
    return [100 * v[a]["hard"] for a in ("AP50", "AP75")]


def fit(k):
    capture.fetch(k)
    with np.load(capture.WORK / (k + ".npz")) as z:
        all_p = {i: z[i] for i in z.files}
    raw = labels()
    from_zip = cal.TRAIN
    with cal.ZipFile(from_zip) as z:
        sizes = {
            n: max(cal.Image.open(cal.BytesIO(z.read("WIDER_train/images/" + n))).size)
            for n in all_p
        }
    ratios = {n: 640 / t for n, t in sizes.items()}
    gt = {}
    for n in all_p:
        q = raw[n]
        valid = (q[:, 4] == 0) & (q[:, 2:4] > 0.0).all(1)
        gt[n] = q[:, :4].astype("d"), np.repeat(valid[:, None], 3, axis=1)
    train, test = (dict(list(all_p.items())[s]) for s in (slice(0, N), slice(N, None)))
    cfg = train_data(train, gt, ratios)
    scans = {}
    for axis in ("level", "confidence"):
        trials = [
            (v, metric(transform(test, ratios, cfg, {axis: v}), gt)) for v in STEPS
        ]
        scans[axis] = {
            "trials": trials,
            "chosen": max(trials, key=lambda t: sum(t[1]))[0],
        }
    candidates = {
        "source": {},
        "rank": {"confidence": 1.0},
        "order": {"confidence": 1.0, "preserve": True},
        "selected": {k: v["chosen"] for k, v in scans.items()},
    }
    for a in cfg["geometry"]:
        candidates[a] = {"level": 1.0, "method": a}
        candidates[a + "_rank"] = {"level": 1.0, "method": a, "confidence": 1.0}
    candidates["selected_joint"] = {**candidates["selected"], "method": "joint"}
    return {
        "regression": cfg,
        "actions": candidates,
        "held": scans,
        "source": read(REPORT / (k + ".json")),
    }


def main():
    if LOCK.exists():
        raise FileExistsError("Existing rules")
    records = {}
    for k in capture.STUDIES:
        start = perf_counter()
        records[k] = fit(k)
        print(
            "fit",
            k,
            records[k]["actions"]["selected"],
            round(perf_counter() - start, 2),
            flush=True,
        )
    save(
        LOCK,
        {"method": digest(__file__), "plan": digest(PLAN), "records": records},
        once=True,
    )


if __name__ == "__main__":
    main()
