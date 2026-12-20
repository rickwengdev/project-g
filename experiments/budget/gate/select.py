"""Explore a fixed fit-only family. Selection requires both domains and both proposal policies."""

import json

import numpy as np

from experiments.direction.metrics import PROXIES

from .replay import EMPTY, OUT, PANELS, ROOT, Panel


def methods():
    yield "geometry", EMPTY
    with np.load(ROOT / "methods.npz") as f:
        for method in f:
            for gain in (0.35, 0.65, 1.0):
                for shape in ("plain", "guarded", "fine"):
                    m = f[method].copy()
                    if shape != "plain":
                        # Keep low-score proposals near their original score. Penalise
                        # weak sibling evidence predominantly for high object logits.
                        m[np.arange(9), 6 * (np.arange(9) % 3) + 4] -= 0.48
                        m[:, -1] -= 0.2
                    if shape == "fine":
                        m[3:] = 0
                    yield f"{method}_{shape}_{gain}", m * gain

        # Follow-up to the UFDD large-face regression. Isolate the role
        # of each pyramid scale without training new parameters on dev.
        for method in ("hard", "conditional"):
            for gain in (0.35, 0.65, 1.0):
                m = f[method].copy()
                m[np.arange(9), 6 * (np.arange(9) % 3) + 4] -= 0.48
                m[:, -1] -= 0.2
                for name, weights in (
                    ("no_p5", [1, 1, 0]),
                    ("p4", [0, 1, 0]),
                    ("soft_p4", [1, 0.35, 0]),
                    ("soft_p3", [0.35, 1, 0]),
                ):
                    yield (
                        f"{method}_{name}_{gain}",
                        m * gain * np.repeat(np.array(weights, "f"), 3)[:, None],
                    )

        # P3-only increases proposal counts with the prior low-score guard.
        # Reduce that guard or remove it. No modification to objectness.
        for method in ("hard", "conditional", "pair"):
            for gain in (0.35, 0.65, 1.0):
                for slope in (0.0, 0.24):
                    m = f[method].copy()
                    m[3:] = 0
                    m[np.arange(3), np.arange(3) * 6 + 4] -= slope
                    m[:3, -1] -= 0.2
                    yield f"{method}_p3_{slope}_{gain}", m * gain


def score(row, baseline):
    d = {}
    advantage = []
    checks = []
    for domain in PANELS:
        for mode in ("fixed", "decoded"):
            b = baseline[domain][mode]
            r = row[domain][mode]
            change = np.array([100 * (r[k] - b[k]) for k in PROXIES])
            d[f"{domain}_{mode}"] = change.tolist()
            advantage.append(float(change[0]))
            checks.extend(
                [change[0] > 0, r["proposals"] <= b["proposals"], r["empty_fp50"] <= b["empty_fp50"]]
            )
            if mode == "decoded":
                checks.append(r["pre_cap"] <= b["pre_cap"])
            if domain == "wider":
                checks.append(change[1:].min() >= -0.02)
    gain = 0.5 * np.min(advantage) + 0.5 * np.mean(advantage)
    return d, float(gain) if all(checks) else None


def run():
    panels = {k: Panel(k, "dev") for k in PANELS}
    experiments = {}
    candidates = dict(methods())
    for name, gate in candidates.items():
        row = {
            domain: {"fixed": p.evaluate(gate, True), "decoded": p.evaluate(gate, False)}
            for domain, p in panels.items()
        }
        experiments[name] = row
        d, u = score(row, experiments["geometry"])
        row["delta_pp"] = d
        row["utility"] = u
        print(
            name,
            [round(m[0], 4) for m in d.values()],
            min(d["wider_decoded"][1:]),
            row["ufdd"]["decoded"]["empty_fp50"],
            u,
            flush=True,
        )
    eligible = [k for k in experiments if experiments[k]["utility"] is not None]
    screened = [
        k for k in eligible if all(min(v[1:]) >= -0.05 for v in experiments[k]["delta_pp"].values())
    ]
    winner = max(screened, key=lambda k: experiments[k]["utility"]) if screened else None
    report = {
        "baseline": "geometry",
        "winner": winner,
        "eligible": eligible,
        "height_screened": screened,
        "arms": experiments,
    }
    print("winner", winner, flush=True)
    if winner:
        np.save(ROOT / "chosen.npy", candidates[winner])
    (OUT / "development.json").write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    run()
