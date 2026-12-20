"""Recheck public AP by two estimators and pair against fixed historical caches."""

import json

import numpy as np

from experiments.direction.verify_results import direct
from experiments.frontier.paired import sample
from experiments.frontier.wider_ap import LEVELS, annotations, evaluate

from .audit import BASE, OUT, digest
from .public import post, read, report_path

HISTORY = {
    "y5p+geom_temp": (
        "data/budget/wider_yolo.npz",
        "fc214e5755b8263468dcfaf2a1b727fc59257de1631e51c6caa7da8f3af5baf1",
    ),
    "y7": (
        "data/adapt/public_y7_base.npz",
        "0cb28b765485063b865d6ea2a54ee2ff6d177838f8435a6169b2dd16c5448b3e",
    ),
    "y7+adaptive": (
        "data/adapt/public_y7_adapt.npz",
        "ad8e989a67358ba00f9a8219526a890d5a30733b5f5abd5c3e1da61ead7c9482",
    ),
}

SEED = 628671


def pairs():
    gt = annotations()
    rng = np.random.default_rng(SEED)
    w = np.vstack([np.ones(61), rng.multinomial(61, np.ones(61) / 61, 4000)])
    scores = {}
    result = {
        "method": "Exploratory only. Paired public WIDER event bootstrap. Image membership during third-party training unknown.",
        "rows": len(gt),
        "draws": 4000,
        "seed": SEED,
        "events": 61,
        "history": HISTORY,
        "scores": {},
        "yv2_minus_pp": {},
    }

    def check(k, pred, first):
        scores[k] = sample(pred, w)
        np.testing.assert_allclose(scores[k][0], first, rtol=0, atol=1.0e-9)
        result["scores"][k] = {
            level: {
                "ap50": float(first[i]),
                "ci95": np.quantile(scores[k][1:, i], [0.025, 0.975]).tolist(),
            }
            for i, level in enumerate(LEVELS)
        }
        print(k, np.round(first * 100, 5), flush=True)

    for k in ("yv2", "m6s"):
        raw = read(k)
        v = json.loads(report_path(k).read_text())
        for label, cut in [("nominal", 0.05), ("exploratory", 0.005)]:
            pred = {n: post(r, cut) for n, r in raw.items()}
            targets = np.array([v[label]["AP50"][lev] for lev in LEVELS])
            for i, lev in enumerate(LEVELS):
                val = direct(
                    pred, {n: (box, mask[:, i]) for n, (box, mask) in gt.items()}
                )
                np.testing.assert_allclose(val["ap50"], targets[i], rtol=0, atol=1.0e-9)
                assert val["correct_at_half"] == v[label]["display"][lev]["tp50"]
                assert val["false_at_half"] == v[label]["display"][lev]["fp50"]
            check(k if label == "nominal" else k + "_005", pred, targets)
            del pred
        del raw
    for k, (path, sha) in HISTORY.items():
        p = BASE / path
        if digest(p) != sha:
            raise ValueError(k)
        with np.load(p) as z:
            pred = dict(z)
        first = evaluate(pred)
        check(k, pred, np.array([first[lev] for lev in LEVELS]))
        del pred
    for k, v in scores.items():
        if k == "yv2":
            continue
        x = 100 * (scores["yv2"] - v)
        result["yv2_minus_pp"][k] = {
            lev: {
                "pp": float(x[0, i]),
                "ci95_pp": np.quantile(x[1:, i], [0.025, 0.975]).tolist(),
            }
            for i, lev in enumerate(LEVELS)
        }
    (OUT / "public_checks.json").write_text(
        json.dumps(result, allow_nan=False, indent=2) + "\n"
    )


if __name__ == "__main__":
    pairs()
