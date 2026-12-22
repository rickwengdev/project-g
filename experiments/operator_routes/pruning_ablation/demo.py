"""Exploratory demo on the existing public time-series task cache."""

import json
import time
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
OUT = ROOT / "data/operator_routes/pruning_ablation"
TASKS = ("Libras", "CricketX", "EOGHorizontalSignal", "ElectricDevices")
MIXERS = ("none", "conv", "attention")
SEEDS = (0, 1, 2)
WIDTH, HIDDEN, KEEP = 24, 48, 12
torch.set_num_threads(4)


class Net(nn.Module):
    def __init__(self, channels, classes, mixer):
        super().__init__()
        self.mixer = mixer
        self.stem = nn.Sequential(
            nn.Conv1d(channels, WIDTH, 3, padding=1),
            nn.GELU(),
            nn.Conv1d(WIDTH, WIDTH, 3, padding=1),
            nn.GELU(),
        )
        self.norm = nn.LayerNorm(WIDTH)
        if mixer == "conv":  # 逐通道卷積加逐點投影
            self.local = nn.Sequential(
                nn.Conv1d(WIDTH, WIDTH, 3, padding=1, groups=WIDTH, bias=False),
                nn.Conv1d(WIDTH, WIDTH, 1, bias=False),
            )
        if mixer == "attention":  # 三個頭的自注意力
            self.qkv = nn.Linear(WIDTH, 3 * WIDTH, bias=False)
            self.proj = nn.Linear(WIDTH, WIDTH, bias=False)
        self.ff = nn.Sequential(
            nn.LayerNorm(WIDTH),
            nn.Linear(WIDTH, HIDDEN),
            nn.GELU(),
            nn.Linear(HIDDEN, WIDTH),
        )
        self.readout = nn.Sequential(
            nn.Linear(WIDTH * 5, 48), nn.GELU(), nn.Linear(48, classes)
        )

    def trunk(self, x):
        """前端加混合層，輸出每個位置的 24 維特徵。"""
        y = self.stem(x.transpose(1, 2)).transpose(1, 2)
        u = self.norm(y)
        if self.mixer == "conv":
            y = y + self.local(u.transpose(1, 2)).transpose(1, 2)
        elif self.mixer == "attention":
            b, n, _ = u.shape
            q, k, v = self.qkv(u).view(b, n, 3, 3, WIDTH // 3).permute(2, 0, 3, 1, 4)
            y = y + self.proj(
                F.scaled_dot_product_attention(q, k, v)
                .transpose(1, 2)
                .reshape(b, n, WIDTH)
            )
        return y

    def hidden(self, y):
        """前饋層的 48 個隱藏通道（GELU 之後）。剪枝裁的就是這些通道。"""
        return self.ff[:3](y)

    def head(self, y, update):
        z = y + update
        pooled = F.adaptive_avg_pool1d(z.transpose(1, 2), 4).flatten(1)
        return self.readout(torch.cat((pooled, z.amax(1)), 1))

    def forward(self, x):
        y = self.trunk(x)
        return self.head(y, self.ff[3](self.hidden(y)))


def load(task):
    with np.load(ROOT / "data/universal_delta/unseen" / f"{task}.npz") as z:
        return [torch.from_numpy(z[k]) for k in ("x", "y", "xt", "yt")]


def train(x, y, mixer, seed, epochs=40):
    torch.manual_seed(seed)
    net = Net(x.shape[-1], int(y.max()) + 1, mixer)
    opt = torch.optim.AdamW(net.parameters(), lr=0.003, weight_decay=0.01)
    plan = torch.optim.lr_scheduler.CosineAnnealingLR(opt, epochs, eta_min=0.0003)
    order = torch.Generator().manual_seed(seed)
    for _ in range(epochs):
        for idx in torch.randperm(len(y), generator=order).split(64):
            opt.zero_grad(set_to_none=True)
            F.cross_entropy(net(x[idx]), y[idx]).backward()
            opt.step()
        plan.step()
    return net.eval().requires_grad_(False)


def kl(teacher, student):
    p = teacher.log_softmax(1)
    return (p.exp() * (p - student.log_softmax(1))).sum(1).mean()


def repairs(net, x, seed):
    """回傳 {方法: (保留通道的輸出權重, 偏置)}。只用最多 128 筆訓練輸入，不用標籤。"""
    pick = torch.randperm(len(x), generator=torch.Generator().manual_seed(seed + 100))[
        :128
    ]
    y = net.trunk(x[pick])
    h = net.hidden(y)  # 筆數 x 位置 x 48
    weight, bias = net.ff[3].weight.T.clone(), net.ff[3].bias.clone()  # 48 x 24
    flat = h.flatten(0, 1).double()
    score = flat.square().mean(0) * weight.double().square().sum(1)  # 通道的重要性
    keep = score.argsort(descending=True)[:KEEP].sort().values
    drop = torch.tensor([i for i in range(HIDDEN) if i not in keep])
    lost = flat[:, drop] @ weight[drop].double()  # 被裁掉的通道原本貢獻的輸出
    design = flat[:, keep]
    plain = torch.linalg.lstsq(design, lost).solution
    both = torch.linalg.lstsq(
        torch.cat([design, torch.ones(len(design), 1, dtype=torch.double)], 1), lost
    ).solution
    out = {
        "直接裁切": (weight[keep], bias),
        "最小平方": (weight[keep] + plain.float(), bias),
        "最小平方加截距": (weight[keep] + both[:-1].float(), bias + both[-1].float()),
    }
    # 梯度蒸餾：以未裁切網路的輸出為目標，只更新保留通道的輸出權重與偏置
    w, b = (t.clone().requires_grad_() for t in out["最小平方加截距"])
    target = net(x[pick])
    fit, stop = torch.arange(len(pick)).split(
        [len(pick) * 2 // 3, len(pick) - len(pick) * 2 // 3]
    )
    opt = torch.optim.Adam([w, b], lr=0.003)
    best = (
        float(
            kl(
                target[stop],
                net.head(y[stop], h[stop][:, :, keep] @ w.detach() + b.detach()),
            )
        ),
        w.detach().clone(),
        b.detach().clone(),
    )
    with torch.enable_grad():
        for _ in range(200):
            opt.zero_grad()
            kl(target[fit], net.head(y[fit], h[fit][:, :, keep] @ w + b)).backward()
            opt.step()
            held = float(
                kl(target[stop], net.head(y[stop], h[stop][:, :, keep] @ w + b))
            )
            if held < best[0]:
                best = (held, w.detach().clone(), b.detach().clone())
    out["梯度蒸餾"] = best[1:]
    return keep, out


@torch.no_grad()
def score_repairs(net, keep, arms, xt, yt):
    y = net.trunk(xt)
    h = net.hidden(y)
    full = net.head(y, net.ff[3](h))
    rows = {"未裁切": (float((full.argmax(1) == yt).float().mean()) * 100, 100.0, 0.0)}
    for name, (w, b) in arms.items():
        logits = net.head(y, h[:, :, keep] @ w + b)
        rows[name] = (
            float((logits.argmax(1) == yt).float().mean()) * 100,
            float((logits.argmax(1) == full.argmax(1)).float().mean()) * 100,
            float(kl(full, logits)),
        )
    return rows


def vote(predictions, truth, classes):
    """多數決；平手時由平手的類別均分。"""
    count = torch.stack([F.one_hot(p, classes) for p in predictions]).sum(0)
    winners = count == count.max(1, keepdim=True).values
    return (
        float((winners[torch.arange(len(truth)), truth] / winners.sum(1)).mean()) * 100
    )


def main():
    clock = time.time()
    repair_rows, accuracy, same, mixed = [], {m: [] for m in MIXERS}, [], []
    for task in TASKS:
        x, y, xt, yt = load(task)
        classes = int(y.max()) + 1
        predictions = {}
        for mixer in MIXERS:
            for seed in SEEDS:
                net = train(x, y, mixer, seed)
                with torch.no_grad():
                    predictions[mixer, seed] = net(xt).argmax(1)
                if mixer == "conv":
                    keep, arms = repairs(net, x, seed)
                    repair_rows.append(score_repairs(net, keep, arms, xt, yt))
            accuracy[mixer].append(
                np.mean(
                    [
                        float((predictions[mixer, s] == yt).float().mean()) * 100
                        for s in SEEDS
                    ]
                )
            )
        same.append(
            np.mean(
                [vote([predictions[m, s] for s in SEEDS], yt, classes) for m in MIXERS]
            )
        )
        mixed.append(
            np.mean(
                [vote([predictions[m, s] for m in MIXERS], yt, classes) for s in SEEDS]
            )
        )
        print(f"{task} 完成，累計 {time.time() - clock:.0f} 秒", flush=True)

    names = list(repair_rows[0])
    table = {
        n: np.mean([[r[n][i] for r in repair_rows] for i in range(3)], 1).tolist()
        for n in names
    }
    print(
        f"\n第一部分  前饋層 {HIDDEN} -> {KEEP} 個通道，卷積混合層，{len(TASKS)} 個任務 x {len(SEEDS)} 個種子的平均"
    )
    print(f"{'方法':<10}{'正確率 %':>10}{'與原模型一致 %':>14}{'KL':>10}")
    for n in names:
        print(f"{n:<10}{table[n][0]:>12.2f}{table[n][1]:>16.2f}{table[n][2]:>12.4f}")
    print(
        f"\n第二部分  混合層比較，{len(TASKS)} 個任務的平均正確率（每格 {len(SEEDS)} 個種子）"
    )
    for m in MIXERS:
        print(f"{m:<10}{np.mean(accuracy[m]):>8.2f}")
    print(f"三個種子投票（同一種混合層）{np.mean(same):>8.2f}")
    print(f"三種混合層各一個投票        {np.mean(mixed):>8.2f}")
    result = dict(
        tasks=TASKS,
        seeds=SEEDS,
        repair=table,
        mixers={m: float(np.mean(v)) for m, v in accuracy.items()},
        per_task_mixers={m: [float(a) for a in v] for m, v in accuracy.items()},
        vote_same=float(np.mean(same)),
        vote_mixed=float(np.mean(mixed)),
        seconds=time.time() - clock,
    )
    OUT.mkdir(exist_ok=True, parents=True)
    (OUT / "demo_result.json").write_text(
        json.dumps(result, ensure_ascii=False, indent=1) + "\n"
    )
    print(
        f"\n總時間 {time.time() - clock:.0f} 秒，結果寫入 data/operator_routes/pruning_ablation/demo_result.json"
    )


if __name__ == "__main__":
    main()
