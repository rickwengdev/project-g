"""Do the saved mixer runs carry any information about which mixer was used?"""

import json
from pathlib import Path

import numpy as np
from scipy import stats

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
PLAN = json.loads((HERE / "plan.json").read_text())
OUT = ROOT / "reports/operator_routes/interchange"
TRIALS = ROOT / "data/phase2/trials"
PROTOCOL = json.loads((ROOT / "experiments/phase2/protocol.json").read_text())
TASKS, SEEDS = PROTOCOL["external_tasks"], PROTOCOL["seeds"]
MIXERS = "equal cross anchored near far mean attention linear conv mamba none".split()


def load():
    acc = np.zeros((len(TASKS), len(MIXERS), len(SEEDS)))
    votes = []
    for i, t in enumerate(TASKS):
        with np.load(ROOT / "data/phase2" / f"{t}.npz") as f:
            y = f["yt"]
        p = np.stack(
            [[np.load(TRIALS / f"{t}_{s}_{m}_24.npy") for s in SEEDS] for m in MIXERS]
        )
        hits = (p == y).mean(-1)
        for j, m in enumerate(MIXERS):
            for k, s in enumerate(SEEDS):
                r = json.loads((TRIALS / f"{t}_{s}_{m}_24.json").read_text())
                assert r["correct"] == round(hits[j, k] * len(y)), (t, m, s)
        acc[i] = 100 * hits
        votes.append((p, y))
    return acc, votes


def plurality(p, y):
    """p: voters x items. Expected accuracy when ties are broken uniformly."""
    n = int(max(p.max(), y.max())) + 1
    count = (p[..., None] == np.arange(n)).sum(0)
    top = count == count.max(1, keepdims=True)
    return 100 * float((top[np.arange(len(y)), y] / top.sum(1)).mean())


def main():
    rng = np.random.default_rng(PLAN["seed"])
    acc, votes = load()
    I, J, K = acc.shape
    g, t, m = acc.mean(), acc.mean((1, 2)), acc.mean((0, 2))
    cell = acc.mean(2)
    inter = cell - t[:, None] - m[None] + g
    ss = {
        "task": J * K * ((t - g) ** 2).sum(),
        "mixer": I * K * ((m - g) ** 2).sum(),
        "task_x_mixer": K * (inter**2).sum(),
        "seed": ((acc - cell[..., None]) ** 2).sum(),
    }
    total = sum(ss.values())
    f = (ss["mixer"] / (J - 1)) / (ss["task_x_mixer"] / ((I - 1) * (J - 1)))
    spread = np.ptp(m)
    draws = np.array(
        [np.ptp(np.stack([r[rng.permutation(J)] for r in cell]).mean(0)) for _ in range(20000)]
    )
    single = acc.mean((1, 2))
    same = np.array([np.mean([plurality(p[j], y) for j in range(J)]) for p, y in votes])
    pick = np.stack([rng.permutation(J)[:K] for _ in range(400)])
    mixed = np.array(
        [np.mean([plurality(p[c, np.arange(K)], y) for c in pick]) for p, y in votes]
    )
    boot = rng.integers(I, size=(20000, I))

    def ci(d):
        return [float(d.mean()), *np.quantile(d[boot].mean(1), [0.025, 0.975]).tolist()]

    p_label = float((1 + (draws >= spread - 1e-12).sum()) / (1 + len(draws)))
    primary = ci(mixed - same)
    if p_label < 0.05 or primary[1] > 0:
        verdict = "distinguishable"
    elif primary[2] < 1.0:
        verdict = "interchangeable"
    else:
        verdict = "undecided"
    out = {
        "runs": int(acc.size),
        "macro": dict(zip(MIXERS, m.round(4).tolist())),
        "variance_percent": {k: float(100 * v / total) for k, v in ss.items()},
        "F": float(f),
        "F_p": float(stats.f.sf(f, J - 1, (I - 1) * (J - 1))),
        "spread": float(spread),
        "spread_under_relabelling_quantiles": np.quantile(draws, [0.05, 0.5, 0.95]).tolist(),
        "relabel_p": p_label,
        "single": float(single.mean()),
        "same_mixer_ensemble": float(same.mean()),
        "mixed_ensemble": float(mixed.mean()),
        "mixed_minus_same": primary,
        "same_minus_single": ci(same - single),
        "per_task": {
            k: dict(single=float(a), same=float(b), mixed=float(c))
            for k, a, b, c in zip(TASKS, single, same, mixed)
        },
        "verdict": verdict,
    }
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "result.json").write_text(json.dumps(out, indent=1) + "\n")
    print(json.dumps({k: v for k, v in out.items() if k != "per_task"}, indent=1))


if __name__ == "__main__":
    main()
