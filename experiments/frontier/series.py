"""Fit weights for actual class scores, not for reconstructing hidden values."""

import json
from time import perf_counter

import numpy as np
from aeon.transformations.collection.convolution_based import MiniRocket, MultiRocket
from sklearn.linear_model import RidgeClassifierCV
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import StandardScaler

from experiments.phase2 import data
from experiments.phase2.extension import context
from experiments.phase2.verify_panel import contrast

from .assets import HERE, LOCAL, OUT

PROTOCOL = json.loads((HERE / "transfer_protocol.json").read_text())
data.SOURCES.update(json.loads((HERE / "transfer_sources.json").read_text()))


def select(oof, labels, columns):
    """Minimize out-of-fold squared class error on a simplex grid."""
    target = np.eye(oof.shape[-1])[labels]
    grid = [(a, b, 10 - a - b) for a in range(11) for b in range(11 - a) if columns == 3 or a + b == 10]
    weights = np.asarray(grid)[:, :columns] / 10
    delta = (oof - target)[:columns].reshape(columns, -1)
    loss = ((weights @ delta) ** 2).mean(1)
    return weights[loss.argmin()]


def scores(kind, train, y, test, seed):
    cls = MultiRocket if kind == 1 else MiniRocket
    tr = cls(n_jobs=1, random_state=seed + (10000 if kind >= 2 else 0))
    scaler = StandardScaler(with_mean=False)
    z = scaler.fit_transform(tr.fit_transform(train[:, None, :]))
    model = RidgeClassifierCV(alphas=np.logspace(-3, 3, 10)).fit(z, y)
    result = []
    for i in range(0, len(test), 128):
        a = model.decision_function(scaler.transform(tr.transform(test[i : i + 128, None, :])))
        if a.ndim == 1:
            a = np.column_stack([-a, a])
        result.append(0.5 + 0.5 * a)
    return np.concatenate(result)


def run_task(task):
    data.prepare(task)
    with np.load(data.CACHE / f"{task}.npz") as f:
        x, y, xt, yt = f["raw"], f["y"], f["raw_test"], f["yt"]
    # One Diatom class has a single training example. Never score that row
    # out of fold. Keep it available to the classifier in all three fits.
    eligible = np.flatnonzero(np.bincount(y)[y] >= 3)
    fixed = np.flatnonzero(np.bincount(y)[y] < 3)
    rx, rt = context(x, "cross"), context(xt, "cross")
    results = []
    for seed in PROTOCOL["seeds"]:
        start = perf_counter()
        oof = np.zeros((4, len(x), len(np.unique(y))))
        cv = StratifiedKFold(n_splits=3, shuffle=True, random_state=seed)
        splits = [
            (np.r_[eligible[a], fixed], eligible[b]) for a, b in cv.split(x[eligible], y[eligible])
        ]
        assert all(not np.intersect1d(a, b).size for a, b in splits)
        assert np.array_equal(np.sort(np.concatenate([b for _, b in splits])), eligible)
        for k in range(4):
            raw = x if k != 2 else rx
            for a, b in splits:
                oof[k, b] = scores(k, raw[a], y[a], raw[b], seed)
        oof = oof[:, eligible]
        w2 = select(oof, y[eligible], 2)
        w3 = select(oof, y[eligible], 3)
        wc = select(oof[[0, 1, 3]], y[eligible], 3)
        # All model choices are final before running the test transforms.
        pred = np.stack(
            [scores(k, x if k != 2 else rx, y, xt if k != 2 else rt, seed) for k in range(4)]
        )
        if not np.isfinite(pred).all():
            raise ValueError("Invalid scores")
        outputs = (
            pred[0],
            pred[1],
            pred[:2].mean(0),
            np.einsum("i,ijk->jk", w2, pred[:2]),
            np.einsum("i,ijk->jk", w3, pred[:3]),
            np.einsum("i,ijk->jk", wc, pred[[0, 1, 3]]),
        )
        correct = {
            key: int((p.argmax(1) == yt).sum())
            for key, p in zip(PROTOCOL["methods"], outputs, strict=True)
        }
        results.append(
            {
                "seed": seed,
                "correct": correct,
                "weights_two": w2.tolist(),
                "weights_residual": w3.tolist(),
                "weights_raw": wc.tolist(),
            }
        )
        print(task, seed, round(perf_counter() - start, 2), flush=True)
    row = {
        "oof_rows": len(eligible),
        "train": len(y),
        "test": len(yt),
        "length": x.shape[1],
        "runs": results,
    }
    (LOCAL / f"{task}_series.json").write_text(json.dumps(row) + "\n")


def summarize():
    tasks = PROTOCOL["tasks"]
    rows = {k: json.loads((LOCAL / f"{k}_series.json").read_text()) for k in tasks}
    means = {
        name: {
            key: float(np.mean([r["correct"][key] for r in row["runs"]]) / row["test"])
            for key in PROTOCOL["methods"]
        }
        for name, row in rows.items()
    }
    result = {
        "datasets": rows,
        "means": means,
        "macro": {k: float(np.mean([row[k] for row in means.values()])) for k in PROTOCOL["methods"]},
        "primary": contrast([r["class_gate_residual"] - r["class_gate_raw"] for r in means.values()]),
    }
    print(result["macro"], result["primary"])
    result["without_singleton_task"] = contrast(
        [
            r["class_gate_residual"] - r["class_gate_raw"]
            for name, r in means.items()
            if name != "DiatomSizeReduction"
        ]
    )
    (OUT / "series.json").write_text(json.dumps(result, indent=2) + "\n")


if __name__ == "__main__":
    import sys

    if len(sys.argv) > 1:
        for key in PROTOCOL["tasks"][int(sys.argv[1]) :: 2]:
            run_task(key)
    else:
        summarize()
