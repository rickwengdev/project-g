"""Learn an affine correction in the student feature subspace, using other students only."""

from __future__ import annotations

import numpy as np
from scipy.linalg import cho_factor, cho_solve
from sklearn.utils.extmath import randomized_svd

from .. import solver


def centered_targets(y, classes):
    return np.eye(classes, dtype="d")[y] - 1.0 / classes


def source(x, y, q, classes):
    """Fixed ridge. Dual form avoids a wide solve in the low-shot panel."""
    x = np.asarray(x, "d")
    t = centered_targets(y, classes)
    mean = x.mean(0)
    x = x - mean
    penalty = max(np.sum(x * x) / x.shape[1], 1.0e-8)
    if len(x) < x.shape[1]:
        gram = x @ x.T
        gram.flat[:: len(gram) + 1] += penalty
        w = x.T @ cho_solve(cho_factor(gram, check_finite=False), t, check_finite=False)
    else:
        gram = x.T @ x
        gram.flat[:: len(gram) + 1] += penalty
        w = cho_solve(cho_factor(gram, check_finite=False), x.T @ t, check_finite=False)
    w -= w.mean(1, keepdims=True)
    b = -mean @ w
    logits = q @ w + b
    scale = max(1.0e-9, np.sqrt(np.mean(logits**2)))
    return w / scale, b / scale, logits / scale


def basis(q, rank=96):
    x = np.asarray(q, "d")
    mu = x.mean(0)
    _, s, v = randomized_svd(
        x - mu,
        n_components=min(rank, len(x) - 1, x.shape[1]),
        n_iter=4,
        random_state=49134,
    )
    # Keep the column-space map explicit to materialize W' and b' once.
    mapping = v.T * (np.sqrt(len(q)) / s.clip(1.0e-5))
    return mapping, -mu @ mapping


def design(q, mapping):
    w, b = mapping
    return np.column_stack([q @ w + b, np.ones(len(q))])


def correct(student, references, features, mapping):
    """Only external centered logits and unlabeled features enter the local solve."""
    w, b, y = student
    if len(references) < 2:
        raise ValueError("Need alternative reference functions")
    z = design(features, mapping)
    h = z.T @ z / len(z)
    h.flat[:: len(h) + 1] += 0.001 * np.trace(h) / len(h)
    g = np.stack([z.T @ (r - y) / len(z) for r in references])
    robust = solver.solve(h, g)
    steps = {
        "mean": solver.reference(h, g),
        "ball": solver.reference(h, g, "ball"),
        "hull": robust.delta,
    }
    result = {}
    for key, delta in steps.items():
        a, c = mapping
        new = (w + a @ delta[:-1], b + c @ delta[:-1] + delta[-1])
        np.testing.assert_allclose(
            features @ new[0] + new[1], y + z @ delta, rtol=1.0e-8, atol=1.0e-8
        )
        result[key] = new
    return result, robust.audit()


def scalars(y, unchanged, updated, folds, classes):
    target = centered_targets(y, classes) * classes / np.sqrt(classes - 1.0)
    ds = updated - unchanged
    h = []
    g = []
    for i in range(5):
        ix = folds == i
        h.append(np.mean(ds[ix] ** 2) + 1.0e-12)
        g.append(np.mean(ds[ix] * (target[ix] - unchanged[ix])))
    h = np.array(h)
    g = np.array(g)
    if (g <= 0.0).any():
        # The feasible scalar direction is constrained to [0,1].
        return 0.0, {"status": "nonpositive_fold", "g": g.tolist(), "h": h.tolist()}
    step = solver.solve(h[:, None, None], g[:, None])
    alpha = float(np.clip(step.delta[0], 0.0, 1.0))
    gain = g * alpha - 0.5 * h * alpha**2
    if gain.min() < -1.0e-10:
        raise ArithmeticError("Unverified interpolation")
    return alpha, {"status": step.status, "gain": gain.tolist(), "dual": step.audit()}


def train_all(train, y, query, names, classes):
    if np.any(np.bincount(y, minlength=classes) != len(y) // classes):
        raise ValueError("Expected balanced source labels")
    folds = (np.arange(len(y)) // classes) % 5
    if not all(len(set(y[folds == f])) == classes for f in range(5)):
        raise ValueError("Class missing from a fold")
    bases = {k: basis(query[k]) for k in names}
    predictions = {
        k: {a: np.zeros((len(y), classes)) for a in ("base", "mean", "hull")}
        for k in names
    }
    result = {}
    meta = {}
    for i in range(6):
        fit = folds != i
        fitted = {k: source(train[k][fit], y[fit], query[k], classes) for k in names}
        for k in names:
            others = [fitted[t][2] for t in names if t != k]
            w, b, _ = fitted[k]
            candidates, proof = correct(fitted[k], others, query[k], bases[k])
            if i < 5:
                for a, out in predictions[k].items():
                    wa, ba = (w, b) if a == "base" else candidates[a]
                    out[~fit] = train[k][~fit] @ wa + ba
                continue
            logits_map, _ = correct(fitted[k], others, query[k], (w, b))
            candidates["score_mix"] = logits_map["hull"]
            for q in ("mean", "hull"):
                alpha, stats = scalars(
                    y, predictions[k]["base"], predictions[k][q], folds, classes
                )
                wa, ba = candidates[q]
                candidates["guard_" + q] = (w + alpha * (wa - w), b + alpha * (ba - b))
                proof["guard_" + q] = {"alpha": alpha, "calibration": stats}
            result[k] = {"base": (w, b), **candidates}
            checks = {}
            for a, (u, c) in result[k].items():
                if (
                    u.shape != w.shape
                    or c.shape != b.shape
                    or not np.isfinite(u).all()
                    or not np.isfinite(c).all()
                ):
                    raise ValueError("Incompatible affine map")
                ref = query[k] @ u + c
                deployed = query[k].astype("f") @ u.astype("f") + c.astype("f")
                checks[a] = float(np.max(abs(ref - deployed)))
                if checks[a] > 0.002:
                    raise ArithmeticError("FP32 fold mismatch")
            meta[k] = {
                "proof": proof,
                "reference": [a for a in names if a != k],
                "max_error": checks,
                "parameters": w.size + len(b),
            }
    return result, meta
