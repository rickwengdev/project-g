"""Independent, feature-count-matched transfer check for a contextual second bank."""

import ctypes as ct
import json
import sys

import numpy as np
from aeon.transformations.collection.convolution_based import MiniRocket
from sklearn.linear_model import RidgeClassifierCV
from sklearn.preprocessing import StandardScaler

from . import data
from .data import CACHE, HERE, OUT, ROOT, SEEDS
from .verify_panel import contrast

SETUP = json.loads((HERE / "extension.json").read_text())


def context(x, mode):
    """Eight ordered blocks; use native scalar-key CVRM exactly, including masked final padding."""
    if mode not in ("equal", "cross"):
        raise ValueError(mode)
    x = np.asarray(x, np.float32)
    v = (x - x.mean(1, keepdims=True)) / x.std(1, keepdims=True).clip(1e-6)
    prev = np.pad(v, ((0, 0), (1, 1)), mode="edge")
    key = np.tanh((prev[:, :-2] + v + prev[:, 2:]) / 3)
    b, n = v.shape
    if not 16 <= n < 100000 or b * n > 100000000:
        raise ValueError("Unsupported signal shape")
    g = 8
    p = (n + 2 * g - 1) // (2 * g)
    width = 2 * g * p
    vp = np.ascontiguousarray(np.pad(v, ((0, 0), (0, width - n))), np.float32)
    kp = np.ascontiguousarray(np.pad(key, ((0, 0), (0, width - n))), np.float32)
    out = np.zeros_like(vp)
    order = np.arange(width, dtype=np.int32).reshape(g, p, 2).transpose(0, 2, 1).flatten()
    links = np.array([[j - 1 if j else g, j + 1] for j in range(g)], np.int32)
    mask = np.zeros_like(vp, np.uint8)
    mask[:, :n] = 1
    lib = "libcvrm.dylib" if sys.platform == "darwin" else "libcvrm.so"
    fn = ct.CDLL(str(ROOT / ".native" / lib)).cvrm
    fn.argtypes = [ct.c_void_p] * 5 + [ct.c_int] * 7 + [ct.c_double] * 3 + [ct.c_void_p] * 2
    fn.restype = ct.c_int
    status = fn(
        *(z.ctypes.data for z in (kp, vp, mask, order, links)),
        b,
        g,
        p,
        1,
        1,
        2,
        int(mode == "equal"),
        0.1,
        0.075,
        0.02,
        out.ctypes.data,
        None,
    )
    if status or not np.isfinite(out).all():
        raise ValueError("Invalid native result")
    return np.ascontiguousarray(v - out[:, :n])


def banks(a, b, seed, n):
    transform = MiniRocket(n_kernels=n, random_state=seed, n_jobs=1)
    tr = transform.fit_transform(a[:, None, :])
    te = np.concatenate(
        [
            transform.transform(x[:, None, :])
            for x in np.array_split(b, max(1, int(np.ceil(len(b) / 128))))
        ]
    )
    return tr, te


def score(features, y, yt):
    tr, te = features
    if tr.shape[1] != 9996 or te.shape[1] != 9996:
        raise ValueError("Budget mismatch")
    scaler = StandardScaler(with_mean=False)
    model = RidgeClassifierCV(alphas=np.logspace(-3, 3, 10))
    model.fit(scaler.fit_transform(tr), y)
    pred = model.predict(scaler.transform(te))
    return int((pred == yt).sum()) / len(yt)


def evaluate(name):
    with np.load(CACHE / f"{name}.npz") as f:
        x, y, t, yt = f["raw"], f["y"], f["raw_test"], f["yt"]
    variants = {"twin": (x, t), "difference": (np.diff(x, axis=1), np.diff(t, axis=1))}
    for kind in ("equal", "cross"):
        variants[kind] = (context(x, kind), context(t, kind))
    scores = {key: [] for key in SETUP["classifiers"]}
    size1, size2 = SETUP["feature_budget"]
    for seed in SEEDS:
        scores["original"].append(score(banks(x, t, seed, 9996), y, yt))
        first = banks(x, t, seed, size1)
        for mode, signals in variants.items():
            second = banks(*signals, seed + 10000, size2)
            combined = [np.concatenate(pair, axis=1) for pair in zip(first, second)]
            scores[mode].append(score(combined, y, yt))
    print(name, "complete", flush=True)
    return {"train": len(y), "test": len(yt), "length": x.shape[1], "runs": scores}


def run():
    data.SOURCES.update(json.loads((HERE / "extension_sources.json").read_text()))
    CACHE.mkdir(exist_ok=True, parents=True)
    rows = {}
    for name in SETUP["tasks"]:
        data.prepare(name)
        rows[name] = evaluate(name)
        (CACHE / f"{name}_bank.json").write_text(json.dumps(rows[name], indent=2) + "\n")
    avg = {k: float(np.mean([r["runs"][k] for r in rows.values()])) for k in SETUP["classifiers"]}
    comp = {
        k: contrast([np.mean(r["runs"][k]) - np.mean(r["runs"]["twin"]) for r in rows.values()])
        for k in ("equal", "difference", "cross")
    }
    OUT.mkdir(exist_ok=True, parents=True)
    (OUT / "extension.json").write_text(
        json.dumps({"mean": avg, "minus_twin": comp, "tasks": rows}, indent=2) + "\n"
    )
    print(avg, comp)


if __name__ == "__main__":
    run()
