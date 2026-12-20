"""Post-lock exploratory analysis. Neither a selection step nor part of the main gate."""

import json
import sys
from time import sleep

import numpy as np
import onnx

from experiments.l4.common import ZERO, examples, finish, save
from experiments.l4.evaluate import measure
from experiments.robust.data import digest

from .build import verify
from .capture import dest, load
from .conditional import estimate as linear_estimate
from .core import FILES, LOCK, OUT, ROOT, replay
from .evaluate import average, stats, weights
from .panels import SPLITS, ground_truth


def trial(k, s, t, gt, parameters):
    records, _, _ = load(k, s)
    base = {}
    variant = {}
    absolute = []
    for name, x in records.items():
        ref = finish(replay(k, x, ZERO))
        base[name] = ref[:, :5]
        variant[name] = finish(replay(k, x, t))[:, :5]
        p = ref[ref[:, 4] >= 0.5]
        u = examples(p, *gt[name])
        absolute.append(u[u[:, 2] >= 0.4])
    w = weights(len(gt))
    old_ap = measure(base, gt, w)
    new = measure(variant, gt, w)
    pairs = np.vstack(absolute)
    out = {"pairs": len(pairs), "change_pp": stats((new - old_ap) * 100)}
    lev = pairs[:, 0].astype(int)
    # Residual target centers from the base match, not new ground-truth matches.
    old = np.linalg.norm(pairs[:, 5:7], axis=1)
    for a, theta in [
        ("pure", parameters["pure"]),
        ("adapt", parameters["adapt"]),
        ("conditional", t),
    ]:
        step = np.asarray(theta)[lev, :2]
        after = np.linalg.norm(pairs[:, 5:7] - step, axis=1)
        out[a] = {
            "mean_relative_error_change_pp": float((after - old).mean() * 100),
            "improved": int((after < old - 1.0e-7).sum()),
            "worse": int((after > old + 1.0e-7).sum()),
        }
    return out, (new - old_ap) * 100


def run(wait, nonnegative=False):
    if nonnegative:
        from .cone import estimate

        label = "nonnegative"
    else:
        estimate = linear_estimate
        label = "probe"
    state = verify()
    t = {k: estimate(k, onnx.load(p)) for k, p in FILES.items()}
    pending = {(k, s) for k in FILES for s in SPLITS}
    truth = {s: ground_truth(s) for s in SPLITS}
    summaries = {s: {} for s in SPLITS}
    draws = {s: {} for s in SPLITS}
    while pending:
        ready = [
            (k, s) for k, s in sorted(pending) if dest(k, s).with_suffix(".ok").exists()
        ]
        if not ready:
            if not wait:
                raise ValueError("Not ready")
            sleep(7)
            continue
        for k, s in ready:
            p = ROOT / label / f"{k}_{s}.npz"
            p.parent.mkdir(parents=True, exist_ok=True)
            if not p.is_file():
                r, x = trial(k, s, t[k], truth[s], state["models"][k]["parameters"])
                np.savez(p, samples=x, info=json.dumps(r, allow_nan=False), coeff=t[k])
            with np.load(p) as f:
                np.testing.assert_array_equal(f["coeff"], t[k])
                summaries[s][k] = json.loads(str(f["info"]))
                draws[s][k] = f["samples"]
            pending.remove((k, s))
            print(k, s, len(pending), flush=True)
    save(
        OUT / (label + ".json"),
        {
            "freeze": digest(LOCK),
            "phase": "exploratory; same frozen cohorts, no new test claim",
            "conditional_proposals": {k: v.tolist() for k, v in t.items()},
            "panels": {
                s: {
                    "output": summaries[s],
                    "conditional_vs_base": stats(average(draws[s])),
                }
                for s in SPLITS
            },
        },
    )


if __name__ == "__main__":
    run("--wait" in sys.argv, "--cone" in sys.argv)
