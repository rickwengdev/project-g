"""Sensitivity of an image-level context prior on public tuning images."""

import numpy as np
from scipy.special import expit, logit

from .calibration_scan import scores, value
from .context_search import baseline
from .geometry_scan import RANK, profile
from .public import OUT, write


def sweep():
    e, t, _x, _m, _prior, top, total, ctx = baseline()
    x = profile(t, 2.5, 0.75, 1.5, 1.75, 0.9, 1.0, 1.0, 1.0, 1.0, 0.15)
    m = e.closest(x)
    raw = 1 - (1 - top) * np.exp(-0.73 * total)
    size = np.sqrt(x[:, 2] * x[:, 3])
    prior = np.log(np.clip(size, 8, 80) / 24)
    departure = np.maximum(0, abs(np.log(x[:, 2] / x[:, 3] / 0.78)) - 0.12)
    key0 = list(RANK)
    key0[5] = key0[6] = key0[9] = 0
    key0[4] = 0
    key0[6] = RANK[6]
    score = logit(scores(t, prior, ctx, *key0)) / 0.6
    rows = []
    for mode in ["flat", "weak", "strong", "middle", "weak_large"]:
        for strength in [0, 0.5, 1.0, 1.5, 2.0, 3.0]:
            cue = 0.09 * ctx[:, 0] + 0.1 * ctx[:, 3]
            if mode == "weak":
                cue *= np.clip((0.85 - raw) / 0.4, 0, 1)
            if mode == "strong":
                cue *= np.clip((raw - 0.2) / 0.4, 0, 1)
            if mode == "middle":
                cue *= np.clip(np.minimum(raw - 0.05, 0.95 - raw) * 4, 0, 1)
            if mode == "weak_large":
                cue *= np.clip((0.85 - raw) / 0.4, 0, 1) * np.clip(
                    (40 - size) / 20, 0, 1
                )
            base = score + strength * cue
            for b in [0.10, 0.15, 0.20, 0.25, 0.30]:
                for aspect in [0, 0.4, 1.0, 2.0]:
                    z = base + b * prior - aspect * departure
                    ap = e.metrics(m, expit(0.60 * z))
                    rows.append(
                        {
                            "mode": mode,
                            "strength": strength,
                            "b": b,
                            "a": aspect,
                            "value": value(ap),
                            "ap": ap.tolist(),
                        }
                    )
    rows.sort(key=lambda x: -x["value"])
    for mode in ["flat", "weak", "strong", "middle", "weak_large"]:
        r = next(x for x in rows if x["mode"] == mode)
        print(
            r["mode"],
            r["strength"],
            r["b"],
            r["a"],
            round(r["value"], 3),
            np.round(r["ap"], 4),
        )
    for a in (0.0, 0.4, 1.0, 2.0):
        r = next(x for x in rows if x["a"] == a)
        print(
            r["mode"],
            r["strength"],
            r["b"],
            r["a"],
            round(r["value"], 3),
            np.round(r["ap"], 4),
        )
    write(OUT / "sensitivity_scan.json", {"cases": len(rows), "best": rows[:15]})


if __name__ == "__main__":
    sweep()
