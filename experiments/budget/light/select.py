"""Select from a finite fit/dev grid. Sparse ranking is always rechecked at export."""

import json

import numpy as np
from scipy.special import expit

from .cache import DATA, OUT
from .eval import DOMAINS, criterion, dev, mapped, score
from .rank import patches, tiny


def offsets(domain, weights):
    x = patches(domain, "dev")
    _, _raw, inputs, levels, _ = dev(domain)
    logits = inputs[levels == 0, 0]
    n = len(logits)
    assert n == len(x)
    delta = weights[:, -1] + logits[:, None] * weights[:, -2]
    for start in range(0, n, 8192):
        idx = slice(start, start + 8192)
        delta[idx] += x[idx].astype("f").reshape(-1, 720) @ weights[:, :720].T
    return logits, delta


def evaluate(arms):
    scores = {}
    for d in DOMAINS:
        raw = mapped(d, tiny("blend0.75"))
        active = dev(d)[3] == 0
        logits, delta = offsets(d, np.stack(list(arms.values())))
        scores.setdefault("stock", []).append(score(d, dev(d)[1]))
        scores.setdefault("tiny", []).append(score(d, raw))
        for j, k in enumerate(arms):
            for gain in (0.05, 0.1, 0.2, 0.35):
                raw[active, 0] = expit(logits + delta[:, j] * gain)
                scores.setdefault(f"{k}_{gain}", []).append(score(d, raw))
    report = {}
    for name, ap in scores.items():
        shift = np.subtract(ap, scores["stock"])
        obj = criterion(shift)
        print(name, np.round(shift.ravel(), 3), round(obj, 4), flush=True)
        report[name] = {
            "ap_percent": np.array(ap).tolist(),
            "delta_pp": shift.tolist(),
            "objective": obj,
        }
    winner = max(report, key=lambda key: report[key]["objective"])
    print(winner, flush=True)
    (OUT / "rank.json").write_text(json.dumps({"winner": winner, "results": report}, indent=2) + "\n")
    return winner


if __name__ == "__main__":
    with np.load(DATA / "rank.npz") as f:
        evaluate(dict(f))
