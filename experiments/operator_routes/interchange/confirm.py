"""Confirm on 44 other tasks that different mixers make complementary errors."""

import hashlib
import itertools
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
from scipy import stats
from torch.nn import functional as F

from experiments.phase2.model import classifier

from ..common import series
from .run import plurality

HERE = Path(__file__).resolve().parent
PLAN_FILE = HERE / "confirm_plan.json"
PLAN = json.loads(PLAN_FILE.read_text())
STORE = series.ROOT / "data/operator_routes/interchange"
OUT = series.ROOT / "reports/operator_routes/interchange"
MIXERS, SEEDS, TASKS = PLAN["mixers"], PLAN["seeds"], series.CONFIRM


def train(name, seed, mode):
    path = STORE / f"{name}_{seed}_{mode}.npy"
    if path.exists():
        return
    x, y, xt, _ = (torch.from_numpy(a) for a in series.load(name))
    torch.manual_seed(seed)
    net = classifier(x.shape[1:-1], x.shape[-1], int(y.max()) + 1, mode, 24)
    opt = torch.optim.AdamW(net.parameters(), lr=0.003, weight_decay=0.01)
    plan = torch.optim.lr_scheduler.CosineAnnealingLR(opt, 40, eta_min=0.0003)
    gen = torch.Generator().manual_seed(seed)
    for _ in range(40):
        for idx in torch.randperm(len(y), generator=gen).split(64):
            opt.zero_grad(set_to_none=True)
            F.cross_entropy(net(x[idx]), y[idx]).backward()
            opt.step()
        plan.step()
    net.eval()
    with torch.inference_mode():
        scores = torch.cat([net(b) for b in xt.split(64)])
    assert torch.isfinite(scores).all()
    tmp = path.with_suffix(".tmp.npy")
    np.save(tmp, scores.numpy())
    tmp.replace(path)


def shard(i, n):
    torch.set_num_threads(1)
    STORE.mkdir(parents=True, exist_ok=True)
    jobs = list(itertools.product(TASKS, SEEDS, MIXERS))
    for j, (t, s, m) in enumerate(jobs):
        if (j * 7) % n == i:
            tick = time.perf_counter()
            train(t, s, m)
            print(j, t, s, m, round(time.perf_counter() - tick, 1), flush=True)


def disagreement(hard):
    """Mean disagreement between mixers minus within mixers, always at different seeds."""
    J, K = hard.shape[:2]
    d = np.mean(hard[:, :, None, None] != hard[None, None], axis=-1)
    off = ~np.eye(K, dtype=bool)
    b = np.array([[d[j, :, k][off].mean() for k in range(J)] for j in range(J)])
    return 100 * (b[~np.eye(J, dtype=bool)].mean() - np.diag(b).mean())


def analyse():
    rng = np.random.default_rng(PLAN["seed"])
    J, K = len(MIXERS), len(SEEDS)
    acc, rows = np.zeros((len(TASKS), J, K)), {}
    votes, excess, null = np.zeros((len(TASKS), J)), [], []
    orders = [list(p) for p in itertools.permutations(range(K))]
    for i, t in enumerate(TASKS):
        y = series.load(t)[3]
        z = np.stack([[np.load(STORE / f"{t}_{s}_{m}.npy") for s in SEEDS] for m in MIXERS])
        p = np.exp(z - z.max(-1, keepdims=True))
        p /= p.sum(-1, keepdims=True)
        hard = z.argmax(-1)
        acc[i] = 100 * (hard == y).mean(-1)
        a = np.arange(J)
        votes[i] = [plurality(hard[j], y) for j in range(J)]
        excess.append(disagreement(hard))
        draws = []
        for _ in range(200):
            shuffled = np.stack([hard[rng.permutation(J), k] for k in range(K)], 1)
            draws.append(disagreement(shuffled))
        null.append(draws)
        rows[t] = {
            "single": acc[i].mean(),
            "vote_same": votes[i].mean(),
            "vote_mixed": np.mean([plurality(hard[a, o], y) for o in orders]),
            "soft_same": np.mean([100 * (p[j].mean(0).argmax(1) == y).mean() for j in range(J)]),
            "soft_mixed": np.mean([100 * (p[a, o].mean(0).argmax(1) == y).mean() for o in orders]),
        }
    for i, t in enumerate(TASKS):
        others = np.delete(acc.mean(2), i, 0).mean(0)
        rows[t]["vote_best_single"] = votes[i, others.argmax()]
    boot = rng.integers(len(TASKS), size=(20000, len(TASKS)))

    def ci(a, b):
        d = np.array([r[a] - r[b] for r in rows.values()])
        w, l = int((d > 1e-9).sum()), int((d < -1e-9).sum())
        return {
            "mean": float(d.mean()),
            "ci95": np.quantile(d[boot].mean(1), [0.025, 0.975]).tolist(),
            "wins": w,
            "losses": l,
            "sign_p": float(stats.binomtest(w, w + l).pvalue),
        }

    cell, I = acc.mean(2), len(TASKS)
    m, t, g = cell.mean(0), cell.mean(1), cell.mean()
    inter = cell - t[:, None] - m[None] + g
    f = (I * ((m - g) ** 2).sum() / (J - 1)) / ((inter**2).sum() / ((I - 1) * (J - 1)))
    draws = np.array(
        [np.ptp(np.stack([r[rng.permutation(J)] for r in cell]).mean(0)) for _ in range(20000)]
    )
    out = {
        "plan": hashlib.sha256(PLAN_FILE.read_bytes()).hexdigest(),
        "networks": int(acc.size),
        "macro": dict(zip(MIXERS, m.tolist())),
        "mixer_F": float(f),
        "mixer_p": float(stats.f.sf(f, J - 1, (I - 1) * (J - 1))),
        "relabel_p": float((1 + (draws >= np.ptp(m) - 1e-12).sum()) / 20001),
        "macro_arms": {k: float(np.mean([r[k] for r in rows.values()])) for k in next(iter(rows.values()))},
        "primary_vote_mixed_minus_same": ci("vote_mixed", "vote_same"),
        "soft_mixed_minus_same": ci("soft_mixed", "soft_same"),
        "vote_same_minus_single": ci("vote_same", "single"),
        "addendum": {
            "excess_disagreement": float(np.mean(excess)),
            "excess_ci95": np.quantile(np.array(excess)[boot].mean(1), [0.025, 0.975]).tolist(),
            "null_macro_quantiles": np.quantile(np.mean(null, 0), [0.025, 0.5, 0.975]).tolist(),
            "best_single_vote_minus_mixed": ci("vote_best_single", "vote_mixed"),
        },
        "per_task": rows,
    }
    out["confirmed"] = out["primary_vote_mixed_minus_same"]["ci95"][0] > 0
    (OUT / "confirm.json").write_text(json.dumps(out, indent=1) + "\n")
    print(json.dumps({k: v for k, v in out.items() if k != "per_task"}, indent=1))


if __name__ == "__main__":
    analyse() if sys.argv[1] == "analyse" else shard(int(sys.argv[1]), int(sys.argv[2]))
