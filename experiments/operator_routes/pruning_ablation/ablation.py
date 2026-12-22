"""Exploratory ablation on the existing public time-series task cache."""

import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).parent))
from demo import HIDDEN, kl, train  # noqa: E402

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
OUT = ROOT / "data/operator_routes/pruning_ablation"
DATA = ROOT / "data/universal_delta/unseen"
SEEDS = (0, 1)
KEEPS, SIZES = (36, 24, 12, 6), (8, 16, 32, 64, 128)
STEPS = 200


def fit(net, y, h, target, keep_count):
    """直接裁切、最小平方、加截距，以及蒸餾（含每一步的 KL）。y、h、target 都只來自校準輸入。"""
    weight, bias = net.ff[3].weight.T.clone(), net.ff[3].bias.clone()
    flat = h.flatten(0, 1).double()
    keep = (
        (flat.square().mean(0) * weight.double().square().sum(1))
        .argsort(descending=True)[:keep_count]
        .sort()
        .values
    )
    drop = torch.tensor([i for i in range(HIDDEN) if i not in keep])
    lost, design = flat[:, drop] @ weight[drop].double(), flat[:, keep]
    # 用虛擬反矩陣解，樣本比通道少時取最小範數解
    plain = torch.linalg.pinv(design) @ lost
    both = (
        torch.linalg.pinv(
            torch.cat([design, torch.ones(len(design), 1, dtype=torch.double)], 1)
        )
        @ lost
    )
    arms = {
        "cut": (weight[keep], bias),
        "ls": (weight[keep] + plain.float(), bias),
        "ls_b": (weight[keep] + both[:-1].float(), bias + both[-1].float()),
    }
    w, b = (t.clone().requires_grad_() for t in arms["ls_b"])
    count = max(1, len(y) // 3)
    a, c = slice(0, len(y) - count), slice(len(y) - count, None)

    def held():
        return float(
            kl(target[c], net.head(y[c], h[c][:, :, keep] @ w.detach() + b.detach()))
        )

    best, curve = (held(), w.detach().clone(), b.detach().clone()), []
    opt = torch.optim.Adam([w, b], lr=0.003)
    with torch.enable_grad():
        for _ in range(STEPS):
            opt.zero_grad()
            loss = kl(target[a], net.head(y[a], h[a][:, :, keep] @ w + b))
            loss.backward()
            opt.step()
            curve.append((float(loss.detach()), held()))
            if curve[-1][1] < best[0]:
                best = (curve[-1][1], w.detach().clone(), b.detach().clone())
    arms["distil"] = best[1:]
    return keep, arms, curve


@torch.no_grad()
def cell(net, x, xt, yt, keep_count, size, seed):
    pick = torch.randperm(len(x), generator=torch.Generator().manual_seed(seed + 100))[
        :size
    ]
    y = net.trunk(x[pick])
    h = net.hidden(y)
    keep, arms, curve = fit(net, y, h, net.head(y, net.ff[3](h)), keep_count)
    ty = net.trunk(xt)
    th = net.hidden(ty)
    full = net.head(ty, net.ff[3](th))
    out = {"full": [100 * float((full.argmax(1) == yt).float().mean()), 0.0]}
    for name, (w, b) in arms.items():
        z = net.head(ty, th[:, :, keep] @ w + b)
        out[name] = [
            100 * float((z.argmax(1) == yt).float().mean()),
            float(kl(full, z)),
        ]
    return out, curve


def main():
    clock, rows, curves = time.time(), [], []
    tasks = json.loads(
        (
            ROOT / "reports/operator_routes/pruning_ablation/ablation_result.json"
        ).read_text()
    )["tasks"]
    for task in tasks:
        with np.load(DATA / f"{task}.npz") as z:
            x, y, xt, yt = (torch.from_numpy(z[k]) for k in ("x", "y", "xt", "yt"))
        for seed in SEEDS:
            net = train(x, y, "conv", seed)
            for keep, size in [(k, 128) for k in KEEPS] + [(12, n) for n in SIZES[:-1]]:
                out, curve = cell(net, x, xt, yt, keep, size, seed)
                rows.append(
                    dict(
                        task=task,
                        seed=seed,
                        keep=keep,
                        size=min(size, len(x)),
                        budget=size,
                        arms=out,
                    )
                )
                if (keep, size) == (12, 128):
                    curves.append(curve)
        print(f"{task} 累計 {time.time() - clock:.0f} 秒", flush=True)
    mean_curve = np.mean(np.log(np.array(curves) + 1e-6), 0)
    doc = dict(
        tasks=tasks,
        seeds=SEEDS,
        rows=rows,
        curve=np.exp(mean_curve).tolist(),
        seconds=time.time() - clock,
    )
    OUT.mkdir(exist_ok=True, parents=True)
    (OUT / "ablation_result.json").write_text(json.dumps(doc) + "\n")
    for label, key, values, fixed in (
        ("保留通道", "keep", KEEPS, ("budget", 128)),
        ("校準筆數", "budget", SIZES, ("keep", 12)),
    ):
        print(f"\n{label}（正確率 % / KL）")
        for v in values:
            chosen = [
                r["arms"] for r in rows if r[key] == v and r[fixed[0]] == fixed[1]
            ]
            print(
                v,
                {
                    a: [
                        round(float(np.mean([c[a][i] for c in chosen])), 4)
                        for i in (0, 1)
                    ]
                    for a in ("full", "cut", "ls", "ls_b", "distil")
                },
            )


if __name__ == "__main__":
    main()
