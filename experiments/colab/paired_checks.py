"""Independent post-hoc diagnostic contrasts, separate from preregistered gates."""

import json

import numpy as np

from experiments.direction.metrics import bootstrap, external_sample
from experiments.frontier.paired import sample
from experiments.frontier.wider_ap import LEVELS

from .audit import OUT, ROOT
from .benchmark import load, verify
from .controls import baseline, read
from .new_panel import ground_truth
from .recovery import check


def ci(x):
    return [float(x[0]), *np.percentile(x[1:], [2.5, 97.5]).tolist()]


def run():
    check()
    verify()
    result = {
        "interpretation": "Each triple is the point estimate and the two marginal 95% bounds in percentage points."
    }
    for split in ("oi", "ufdd"):
        gt = ground_truth(split)
        order = {k: i for i, k in enumerate(sorted(gt))}
        draws = bootstrap(len(order))
        data = {}
        for arm in ("motion", "fixed", "guard"):
            rows = load("audit_" + split, arm)
            data[arm] = external_sample(rows, gt, order, draws)[:, 0]
            expected = read("audit_" + split)["results"]["selected" if arm == "guard" else arm][
                "overall"
            ]["ap"]
            np.testing.assert_allclose(data[arm][0], expected, rtol=0, atol=1.0e-9)
        result[split] = {"fixed_minus_motion": ci(100 * (data["fixed"] - data["motion"]))}
    draws = bootstrap(61)
    data = {}
    for k in ("motion", "joint", "fixed"):
        data[k] = sample(baseline("wider", k), draws)
    for k, p in [("search", "topology"), ("restored", "restored")]:
        with np.load(ROOT / (p + ".npz")) as f:
            data[k] = sample({key: f[key] for key in f.files if key != "spec"}, draws)
    total = data["joint"] - data["motion"]
    restored_effect = data["joint"] - data["restored"]
    interaction = restored_effect - (data["search"] - data["motion"])
    rescue = data["fixed"] - data["joint"]
    result["public"] = {
        k: {
            "interaction": ci(100 * interaction[:, i]),
            "recovered_pp": ci(100 * rescue[:, i]),
            "recovered_pct_of_observed_drop": float(-100 * rescue[0, i] / total[0, i]),
        }
        for i, k in enumerate(LEVELS)
    }
    (OUT / "paired_checks.json").write_text(json.dumps(result, indent=2) + "\n")


if __name__ == "__main__":
    run()
