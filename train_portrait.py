"""Pretrain for flip invariance, fit shared-feature age and identity heads, calibrate cutoffs."""

import itertools
import json

from scipy.linalg import cho_factor, cho_solve

from curate import BINS
from dataset import partitions
from engine import DATA, MODELS, REPORTS, np
from model import representation
from portrait import portrait_features
from protocol import trials
from train import cutoff, fit_id, open_scores


def pretrain(x, flip):
    """Learn an unlabeled feature metric from original vs mirrored training crops."""
    views = np.vstack((x, flip)).astype(np.float64)
    mean = views.mean(0)
    std = views.std(0).clip(1e-6)
    diff = (x - flip) / std
    # The quadratic form w.T @ nuisance @ w is mean squared disagreement between views.
    nuisance = diff.T @ diff / len(x)
    return mean, std, nuisance


def error_by_age(y, p):
    err = np.abs(y - p)
    groups = [err[(y >= lo) & (y < hi)] for lo, hi in itertools.pairwise(BINS)]
    return float(err.mean()), float(np.mean([g.mean() for g in groups if g.size]))


def fit_shared_age(x, flip, y, train, tune, cal, weights):
    mean, std, metric = pretrain(x[train], flip)
    np.savez(DATA / "view_metric.npz", mean=mean, std=std, metric=metric)
    a = (x[train] - mean) / std
    b = (flip - mean) / std
    target = y[train]
    candidates = []
    best = np.inf
    # Compare to plain ridge and to paired learning without distribution weighting.
    variants = [("plain", a, target, np.ones(len(a)), [0.0])]
    paired = np.vstack((a, b))
    variants.extend(
        [
            ("paired", paired, np.tile(target, 2), np.ones(2 * len(a)) * 0.5, [0.0, 0.15]),
            (
                "half_weighting",
                paired,
                np.tile(target, 2),
                np.tile((1 + weights) * 0.5, 2) * 0.5,
                [0.0, 1.0, 3.0],
            ),
            (
                "balanced",
                paired,
                np.tile(target, 2),
                np.tile(weights, 2) * 0.5,
                [0.0, 0.25, 1.0, 3.0, 9.0],
            ),
        ]
    )
    for name, features, ages, w, penalties in variants:
        mx = np.average(features, axis=0, weights=w)
        my = np.average(ages, weights=w)
        scale = np.sqrt(w)
        design = (features - mx) * scale[:, None]
        gram = design.T @ design
        rhs = design.T @ ((ages - my) * scale)
        for penalty in penalties:
            for ridge in (200, 1000, 2400, 4000, 8000):
                matrix = gram + (penalty * len(a)) * metric
                matrix.flat[:: len(matrix) + 1] += ridge
                coef = cho_solve(cho_factor(matrix, check_finite=False), rhs, check_finite=False)
                age_w = coef / std
                bias = my - mx @ coef - mean @ age_w
                pred = np.clip(x[tune] @ age_w + bias, 0, 110)
                mae, macro = error_by_age(y[tune], pred)
                objective = 0.55 * mae + 0.45 * macro
                candidate = {
                    "method": name,
                    "view_penalty": penalty,
                    "ridge": ridge,
                    "mae": mae,
                    "macro_mae": macro,
                    "objective": objective,
                }
                candidates.append(candidate)
                if objective < best:
                    best, chosen, w_final, bias_final = objective, candidate, age_w, bias
    errors = np.abs(y[cal] - np.clip(x[cal] @ w_final + bias_final, 0, 110))
    radius = float(np.sort(errors)[int(np.ceil(0.90 * (len(cal) + 1))) - 1])
    return {"age_weights": w_final, "age_bias": bias_final, "radius": radius}, {
        "tuning": candidates,
        "chosen": chosen,
        "radius": radius,
        "pretraining_pairs": len(train),
    }


def fit():
    with np.load(DATA / "curated.npz") as c:
        tr, w, hashes = c["rows"], c["weights"], c["hashes"]
    with np.load(DATA / "portraits.npz") as f:
        ids, ages, v, z, valid = f["ids"], f["ages"], f["v"], f["z"], f["score"] > 0
        train, tune, cal, _ = partitions(ids)
        if not (
            np.isin(tr, train).all()
            and np.array_equal(hashes, f["hashes"][tr])
            and np.array_equal(train, f["train_rows"])
            and valid[tr].all()
        ):
            raise ValueError("Curated records must be a subset of the train split")
        rows = np.searchsorted(train, tr)
        flip = portrait_features(f["flip_v"][rows], f["flip_z"][rows])
    tune, cal = tune[valid[tune]], cal[valid[cal]]
    ident, id_info = fit_id(v, ids, tr, tune)
    desc = representation(v, ident["center"], ident["projection"], ident["q_mean"], ident["q_std"])
    s, labels = open_scores(desc, next(trials(ids)), valid, ident["pair_weights"])
    threshold = cutoff(s[labels < 0].max(1), 0.01)
    age, age_info = fit_shared_age(portrait_features(v, z), flip, ages, tr, tune, cal, w)
    report = {
        "identity": id_info,
        "age": age_info,
        "threshold": threshold,
        "train": len(tr),
        "tune": len(tune),
        "cal": len(cal),
    }
    print("chosen", age_info["chosen"], threshold)
    np.savez(MODELS / "project_g_portrait.npz", **ident, **age, threshold=threshold)
    (REPORTS / "training_portrait.json").write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    fit()
