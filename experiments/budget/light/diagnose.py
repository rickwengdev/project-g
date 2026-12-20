"""Development diagnostics only, never rewrite the frozen candidate."""

import json

import numpy as np
from scipy.special import expit

from .cache import DATA, OUT
from .eval import DOMAINS, criterion, dev, mapped, score
from .rank import tiny
from .select import offsets


def residuals(domain):
    x = np.load(DATA / f"{domain}_train.npy")
    use = (x[:, 35] == 0) & (x[:, 36] == 0) & (x[:, 37] > 0.38) & (x[:, 38] > 0) & (x[:, 39] > 0)
    r = x[use]
    size = r[:, 2:4] + r[:, 4:6]
    center = (r[:, 33:35] - r[:, 31:33]) / 2
    return {"survivors": len(r), "median_xy_fraction_of_wh": np.median(center / size, axis=0).tolist()}


def run():
    with np.load(DATA / "rank.npz") as fp:
        weight = fp["hit"]
    arms = {}
    for d in DOMAINS:
        raw = mapped(d, tiny("blend0.75"))
        active = dev(d)[3] == 0
        logits, delta = offsets(d, weight[None])
        stock = score(d, dev(d)[1])
        for gain in (0.0, 0.05, 0.1, 0.15):
            for shift in (0.0, -0.1, -0.2, -0.3):
                raw[active, 0] = expit(logits + delta[:, 0] * gain + shift)
                arms.setdefault((gain, shift), []).append(score(d, raw) - stock)
    results = [
        {
            "gain": g,
            "offset": shift,
            "delta_pp": np.asarray(v).tolist(),
            "objective": criterion(np.array(v)),
        }
        for (g, shift), v in arms.items()
    ]
    out = {"fit_residuals": {d: residuals(d) for d in DOMAINS}, "dev_score_offset": results}
    (OUT / "diagnostics.json").write_text(json.dumps(out, indent=2) + "\n")


if __name__ == "__main__":
    run()
