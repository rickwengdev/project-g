"""Independent, post hoc Core ML cross-check of the narrow YOLOv7 medium crossing."""

from time import perf_counter

import numpy as np

from experiments.colab.benchmark import wider_images
from experiments.frontier.paired import sample
from experiments.frontier.wider_ap import LEVELS, evaluate
from experiments.l4.common import save
from experiments.robust.data import digest

from .build import verify
from .core import LOCK, OUT, ROOT
from .deploy import detector
from .evaluate import weights

KEY = "y7"
GOALS = np.array([0.965, 0.955, 0.87])


def run():
    verify()
    names = ("base", "adapt")
    models = [detector(KEY, k, True) for k in names]
    pred = {k: {} for k in names}
    start = perf_counter()
    for i, (identity, im) in enumerate(wider_images()):
        for j in [0, 1] if i % 2 else [1, 0]:
            pred[names[j]][identity] = models[j](im)
        if i % 400 == 0:
            print("captured", i, round(perf_counter() - start, 1), flush=True)
    w = weights(61)
    rows = {}
    for k in names:
        scores = evaluate(pred[k])
        np.savez(ROOT / f"public_{KEY}_{k}.npz", **pred[k])
        rows[k] = sample(pred[k], w)
        np.testing.assert_allclose(
            rows[k][0], [scores[lev] for lev in LEVELS], rtol=0, atol=1.0e-10
        )
    cols = {}
    for i, l in enumerate(LEVELS):
        a, b = rows["base"][:, i], rows["adapt"][:, i]
        delta = 100 * (b - a)
        cols[l] = {
            "base": float(a[0]),
            "adapt": float(b[0]),
            "pp": float(delta[0]),
            "ci95_pp": np.quantile(delta[1:], [0.025, 0.975]).tolist(),
            "score_ci95": np.quantile(b[1:], [0.025, 0.975]).tolist(),
            "margin_pp": float(100 * (b[0] - GOALS[i])),
        }
    save(
        OUT / "boundary.json",
        {
            "model": KEY,
            "lock": digest(LOCK),
            "purpose": "Post-hoc check on the same 3226 WIDER public validation images. No model selection.",
            "backend": "Core ML ALL with CPU fallback",
            "events": 61,
            "repetitions": 4000,
            "results": cols,
            "thresholds_met": bool((rows["adapt"][0] >= GOALS).all()),
        },
    )
    print(cols)


if __name__ == "__main__":
    run()
