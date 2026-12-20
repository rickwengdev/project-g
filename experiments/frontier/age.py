"""Two spatial moments and a within-identity longitudinal objective, fit on train only."""

import itertools
import json

import numpy as np
from scipy.linalg import cho_factor, cho_solve

from curate import BINS
from dataset import partitions
from engine import DATA, MODELS, unit
from evaluate import age_quality, bootstrap
from silicon import SiliconHeads
from train_portrait import error_by_age
from train_silicon import load_cache

from .assets import LOCAL, OUT


def inputs(v, z, spread):
    return np.concatenate([unit(v), np.arcsinh(z), np.log1p(spread)], axis=-1)


def predict(x, params):
    return (x @ params["w"] + params["bias"]).clip(0, 110)


def fit(x, y, people, tr, tune, weight):
    # Standardize on training examples. Under group centering, subtract
    # the between-identity scatter from total scatter to get within scatter.
    mu = x[tr].mean(0, dtype="d")
    std = x[tr].std(0, dtype="d").clip(1.0e-6)
    a = (x[tr] - mu) / std
    mean = np.average(a, 0, weights=weight)
    origin = np.average(y[tr], weights=weight)
    a -= mean
    labels = y[tr] - origin
    groups = np.unique(people[tr], return_inverse=True)[1]
    group_x = []
    group_y = []
    for i in np.unique(groups):
        sel = groups == i
        w = weight[sel]
        group_x.append(w @ a[sel] / np.sqrt(w.sum()))
        group_y.append(w @ labels[sel] / np.sqrt(w.sum()))
    a *= np.sqrt(weight[:, None])
    gram = a.T @ a
    target = a.T @ (labels * np.sqrt(weight))
    centres = np.asarray(group_x)
    within = gram - centres.T @ centres
    diffs = target - centres.T @ np.asarray(group_y)
    best_cost = np.inf
    trials = []
    for eta in (0.0, 0.5, 2.0):
        for alpha in (1200.0, 3000.0, 6000.0, 12000.0):
            lhs = gram + eta * within
            lhs.flat[:: len(lhs) + 1] += alpha
            beta = cho_solve(
                cho_factor(lhs, overwrite_a=True, check_finite=False),
                target + eta * diffs,
                check_finite=False,
            )
            params = {"w": beta / std, "bias": origin - beta @ mean - (beta / std) @ mu}
            pred = predict(x[tune], params)
            mae, macro = error_by_age(y[tune], pred)
            cost = 0.55 * mae + 0.45 * macro
            row = {"within_weight": eta, "ridge": alpha, "mae": mae, "macro": macro, "objective": cost}
            trials.append(row)
            if cost < best_cost:
                best_cost = cost
                best = params
                choice = row
    return best, {"selection": choice, "candidates": trials}


def train():
    ids, y, v, z, valid = load_cache()
    with np.load(LOCAL / "age_spread.npz") as s, np.load(DATA / "silicon.npz") as base:
        if not np.array_equal(s["hashes"], base["hashes"]):
            raise ValueError("Age order mismatch")
        x = inputs(v, z, s["spread"])
    train_ids, tune, cal, _ = partitions(ids)
    with np.load(DATA / "curated.npz") as curated:
        tr = curated["rows"]
        assert np.isin(tr, train_ids).all() and valid[tr].all()
        weight = curated["weights"]
    tune, cal = [ix[valid[ix]] for ix in (tune, cal)]
    model, report = fit(x, y, ids, tr, tune, weight)
    baseline = SiliconHeads().estimate(v, z)
    alt = predict(x, model)
    # Tune one convex blend, no extra backbone. Keep the original endpoint.
    candidates = []
    for a in np.arange(0, 1.01, 0.1):
        mae, macro = error_by_age(y[tune], baseline[tune] * (1 - a) + alt[tune] * a)
        candidates.append((0.55 * mae + 0.45 * macro, float(a)))
    model["mix"] = min(candidates)[1]
    pred = baseline * (1 - model["mix"]) + alt * model["mix"]
    model["radius"] = float(np.sort(np.abs(y[cal] - pred[cal]))[int(np.ceil((len(cal) + 1) * 0.9)) - 1])
    report.update(
        train_count=len(tr),
        tune_count=len(tune),
        cal_count=len(cal),
        mix=model["mix"],
        tuning_curve=candidates,
        radius=model["radius"],
    )
    np.savez(MODELS / "age_moments.npz", **model)
    (OUT / "age_fit.json").write_text(json.dumps(report, indent=2) + "\n")
    print(report["selection"], model["mix"], model["radius"], flush=True)


def evaluate():
    ids, y, v, z, valid = load_cache()
    with np.load(LOCAL / "age_spread.npz") as s, np.load(MODELS / "age_moments.npz") as model:
        x = inputs(v, z, s["spread"])
        baseline = SiliconHeads().estimate(v, z)
        alt = predict(x, model)
        mix = float(model["mix"])
        radius = float(model["radius"])
        pred = baseline * (1 - mix) + alt * mix
    ix = partitions(ids)[-1]
    candidates = {"native": baseline, "moments": alt, "frontier": pred}
    if (LOCAL / "age_mivolo.npz").exists():
        with np.load(LOCAL / "age_mivolo.npz") as f:
            assert np.array_equal(f["ix"], ix) and np.array_equal(f["valid"], valid[ix])
            other = np.full(len(ids), np.nan)
            other[ix] = f["age"]
            candidates["mivolo_v2_face_only"] = other
    ix = ix[valid[ix]]
    result = {"n": len(ix), "subjects": len(set(ids[ix])), "models": {}}
    for name, a in candidates.items():
        assert np.isfinite(a[ix]).all()
        r = age_quality(y[ix], a[ix], radius if name == "frontier" else None)
        r["groups"] = {}
        for lo, hi in itertools.pairwise(BINS):
            sub = ix[(y[ix] >= lo) & (y[ix] < hi)]
            r["groups"][str(lo)] = age_quality(y[sub], a[sub])
        r["delta_vs_native"] = bootstrap(
            (np.abs(y[ix] - a[ix]) - np.abs(y[ix] - baseline[ix]))[:, None], ids[ix]
        )
        result["models"][name] = r
        print(name, round(r["mae"], 4), r["delta_vs_native"], flush=True)
    (OUT / "age.json").write_text(json.dumps(result, indent=2) + "\n")


if __name__ == "__main__":
    import sys

    if "--cached" not in sys.argv:
        train()
    evaluate()
