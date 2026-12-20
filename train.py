"""Fit only on train identities. Select by tuning identities. Calibrate on separate people."""

import json

from sklearn.linear_model import LogisticRegression, Ridge

from dataset import SEED, partitions
from engine import DATA, MODELS, REPORTS, np, unit
from model import age_features, centroid, pair_features, representation, scores
from protocol import trials


def subject_pairs(ids, negatives=150000):
    positives = []
    for name in np.unique(ids):
        rows = np.flatnonzero(ids == name)
        positives.append(np.stack([rows[a] for a in np.triu_indices(len(rows), 1)], 1))
    pos = np.concatenate(positives)
    rng = np.random.default_rng(SEED)
    neg = rng.integers(0, len(ids), (negatives * 2, 2))
    neg = neg[ids[neg[:, 0]] != ids[neg[:, 1]]][:negatives]
    return np.vstack((pos, neg)).T, len(pos)


def fit_pairs(x, pairs, n_pos):
    a, b = pairs
    sim = np.concatenate(
        [
            np.einsum("ij,ij->i", x[i, :512], x[j, :512])
            for i, j in zip(np.array_split(a, 48), np.array_split(b, 48))
        ]
    )
    f = pair_features(sim, x[a, 512], x[b, 512])
    clf = LogisticRegression(C=1.0, max_iter=200, class_weight="balanced")
    clf.fit(f, np.arange(len(a)) < n_pos)
    # Positive rescaling and common bias do not affect ranking. Calibrate a fresh cutoff below.
    w = clf.coef_[0]
    return (w / w[0]).astype(np.float32)


def cutoff(impostor, max_rate):
    """Lowest safe threshold for the observed scores, including tied scores."""
    s = np.sort(np.asarray(impostor, dtype=np.float32))[::-1]
    k = int(len(s) * max_rate)
    return float(np.nextafter(s[k], np.float32(np.inf)))


def fit_id(v, ids, train, tune):
    x = unit(v[train])
    center = x.mean(axis=0)
    q = np.linalg.norm(v[train], axis=1)
    residuals = x.copy()
    for name in np.unique(ids[train]):
        mask = ids[train] == name
        residuals[mask] -= x[mask].mean(0)
    cov = residuals.T @ residuals
    values, axes = np.linalg.eigh(cov / np.diag(cov).mean())
    pairs, n_pos = subject_pairs(ids[train])
    pos = ids[tune, None] == ids[tune][None, :]
    upper = np.triu(np.ones(pos.shape, bool), k=1)
    report, best, params = [], -1, None
    for penalty in (0.25, 1.0, 4.0, 16.0, 128.0):
        weights = np.sqrt((1 + penalty) / (values + penalty))
        projection = (axes * weights) @ axes.T
        args = (center, projection, q.mean(), q.std())
        z = representation(v[train], *args)
        w = fit_pairs(z, pairs, n_pos)
        val = representation(v[tune], *args)
        s = scores(val, val, w)
        rates = []
        for far in (0.01, 0.001, 0.0001):
            threshold = cutoff(s[upper & ~pos], far)
            rates.append(float(np.mean(s[upper & pos] >= threshold)))
        report.append({"penalty": penalty, "tune_tar": rates})
        if np.mean(rates) > best:
            best = np.mean(rates)
            params = {
                "center": center,
                "projection": projection,
                "q_mean": q.mean(),
                "q_std": q.std(),
                "pair_weights": w,
                "penalty": penalty,
            }
    return params, {
        "positive_pairs": n_pos,
        "negative_pairs": pairs.shape[1] - n_pos,
        "candidates": report,
        "chosen": params["penalty"],
    }


def fit_age(v, z, original, ages, train, tune, cal):
    x = age_features(v, z, original)
    mu, sd = x[train].mean(0), np.maximum(x[train].std(0), 1e-5)
    scaled = (x - mu) / sd
    candidates, best = [], np.inf
    for mbf_scale in (0.0, 0.15, 0.5, 1.0):
        scale = np.ones(x.shape[1])
        scale[:512] = mbf_scale
        scale[-1] = 8.0
        for alpha in (100, 1000, 5000, 20000):
            reg = Ridge(alpha=alpha).fit(scaled[train] * scale, ages[train])
            w = reg.coef_ * scale / sd
            bias = reg.intercept_ - mu @ w
            pred = np.clip(x[tune] @ w + bias, 0, 110)
            mae = float(np.mean(np.abs(ages[tune] - pred)))
            config = {"mbf_scale": mbf_scale, "alpha": alpha, "tune_mae": mae}
            candidates.append(config)
            if mae < best:
                best, choice, weights, intercept = mae, config, w, bias
    errors = np.abs(ages[cal] - np.clip(x[cal] @ weights + intercept, 0, 110))
    radius = float(np.sort(errors)[int(np.ceil((len(errors) + 1) * 0.9)) - 1])
    return {"age_weights": weights, "age_bias": intercept, "radius": radius}, {
        "candidates": candidates,
        "chosen": choice,
        "radius": radius,
    }


def prototypes(x, enrollment, valid, pool=centroid):
    def one(ix):
        selected = ix[valid[ix]]
        if not len(selected):
            return np.zeros(x.shape[1], x.dtype)
        return pool(x[selected])

    return np.stack([one(ix) for ix in enrollment])


def open_scores(x, trial, valid, weights=None):
    enrollment, probes, labels = trial
    gallery = prototypes(
        x, enrollment, valid, centroid if weights is not None else lambda rows: unit(rows.mean(0))
    )
    s = scores(x[probes], gallery, weights) if weights is not None else x[probes] @ gallery.T
    s[~valid[probes]] = -np.inf
    s[:, ~valid[enrollment].any(1)] = -np.inf
    return s, labels


def main(detector="int8"):
    suffix = "" if detector == "int8" else "_fp32"
    with np.load(DATA / f"features_{detector}.npz") as f:
        ids, ages, v, z, base = [f[k] for k in ("ids", "ages", "v", "z", "base")]
    valid = np.isfinite(base)
    parts = partitions(ids)
    train, tune, cal = [ix[valid[ix]] for ix in parts[:3]]
    ident, i_report = fit_id(v, ids, train, tune)
    age, a_report = fit_age(v, z, base, ages, train, tune, cal)
    x = representation(v, ident["center"], ident["projection"], ident["q_mean"], ident["q_std"])
    scores_cal, labels = open_scores(x, next(trials(ids)), valid, ident["pair_weights"])
    threshold = cutoff(scores_cal[labels < 0].max(1), 0.01)
    report = {
        "seed": SEED,
        "splits": {},
        "identity": i_report,
        "age": a_report,
        "open_threshold": threshold,
        "cal_unknown_probes": int((labels < 0).sum()),
    }
    for name, ix in zip(("train", "tune", "cal", "test"), parts):
        report["splits"][name] = {
            "subjects": len(np.unique(ids[ix])),
            "images": len(ix),
            "detected": int(valid[ix].sum()),
        }
    REPORTS.mkdir(exist_ok=True)
    (REPORTS / f"training{suffix}.json").write_text(json.dumps(report, indent=2) + "\n")
    np.savez(MODELS / f"project_g{suffix}.npz", **ident, **age, threshold=threshold)
    print(report["splits"], i_report["chosen"], a_report["chosen"], threshold, age["radius"])


if __name__ == "__main__":
    import sys

    main(*sys.argv[1:])
