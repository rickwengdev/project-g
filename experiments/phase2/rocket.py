"""Run the external aeon baseline in a separate environment."""

import json
import time

import numpy as np
from aeon.transformations.collection.convolution_based import MiniRocket
from sklearn.linear_model import RidgeClassifierCV
from sklearn.preprocessing import StandardScaler

from .data import CACHE, ROOT, SEEDS, TASKS


def load(name):
    if name == "ford":
        with np.load(ROOT / "data/cross/input_ford.npz") as f:
            # Original files are already series-normalized. Use their unmodified samples.
            a, b = [
                np.loadtxt(ROOT / "data/cross" / ("FordA_" + p + ".tsv"), dtype=np.float32)
                for p in ("TRAIN", "TEST")
            ]
            return a[:, 1:].copy(), f["y"], b[:, 1:].copy(), f["labels"]
    with np.load(CACHE / f"{name}.npz") as f:
        return f["raw"], f["y"], f["raw_test"], f["yt"]


def run(name, seed):
    x, y, xt, yt = load(name)
    mixer = MiniRocket(n_jobs=1, random_state=seed)
    scale = StandardScaler(with_mean=False)
    model = RidgeClassifierCV(alphas=np.logspace(-3, 3, 10))
    start = time.perf_counter()
    z = scale.fit_transform(mixer.fit_transform(x[:, None, :]))
    model.fit(z, y)
    fit_seconds = time.perf_counter() - start
    output = []
    for i in range(0, len(yt), 128):
        output.append(model.predict(scale.transform(mixer.transform(xt[i : i + 128, None, :]))))
    pred = np.concatenate(output)
    record = {
        "mode": "minirocket",
        "dataset": name,
        "seed": seed,
        "features": z.shape[1],
        "train": len(x),
        "test": len(xt),
        "correct": int(np.sum(yt == pred)),
        "alpha": float(model.alpha_),
        "train_s": round(fit_seconds, 4),
    }
    path = CACHE / "trials" / f"{name}_{seed}_minirocket.json"
    np.save(path.with_suffix(".npy"), pred)
    path.write_text(json.dumps(record) + "\n")
    print(name, seed, z.shape, flush=True)


if __name__ == "__main__":
    (CACHE / "trials").mkdir(exist_ok=True)
    for task in [*TASKS, "ford"]:
        for seed in SEEDS:
            run(task, seed)
