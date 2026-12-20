"""Fit independent source experts. No target descriptor or cross-expert gradients."""

import hashlib
import json
from pathlib import Path
from time import perf_counter

import numpy as np
import torch
from torch.nn import functional as F

SEEDS = list(range(813410, 813415))
STEPS = 160
DOMAINS = ("wider", "ufdd")
PIVOT = float(np.log(0.05 / 0.95))


def draw(table, rng):
    # Paired foreground/background samples use independent draws from the same domain.
    return [
        table[rng.choice(np.flatnonzero(mask), 2048)]
        for mask in (table[:, 2] > 0.30, table[:, 2] >= 0.5, table[:, 2] < 0.5)
    ]


def sample(data, names, d, device):
    # Independent deterministic RNGs prevent perturbing a held-out source from
    # affecting even the order in which the other experts see their data.
    batches = [
        draw(data[k + "_" + d], np.random.default_rng(seed + 100 * DOMAINS.index(d)))
        for k in names
        for seed in SEEDS
    ]
    return [
        torch.from_numpy(np.stack(a)).to(device) for a in zip(*batches, strict=True)
    ]


def params(v):
    center = 0.035 * torch.tanh(v[:, :, :2])
    size = 0.08 * torch.tanh(v[:, :, 2:4])
    score = 0.05 * torch.tanh(v[:, :, 4])
    score = score - score.amax(1, keepdim=True)
    return torch.cat((center, size, score.unsqueeze(-1)), dim=2)


def overlap(x, t):
    pix = x[:, :, 3:5]
    center = x[:, :, 5:7]
    gt_half = 0.5 * (x[:, :, 7:9] + pix)
    pred_half = 0.5 * (torch.exp(t[:, :, 2:4]) + pix)
    a = torch.minimum(center + gt_half, t[:, :, :2] + pred_half)
    b = torch.maximum(center - gt_half, t[:, :, :2] - pred_half)
    inter = (a - b).clamp_min(0).prod(2)
    return inter / (4 * (pred_half.prod(2) + gt_half.prod(2)) - inter).clamp_min(1.0e-7)


def gains(batch, rule, idx):
    geom, pos, neg = batch

    def delta(x):
        return rule[idx, x[:, :, 0].long()]

    def objective(iou):
        return (
            0.20 * iou
            + 0.48 * torch.sigmoid((iou - 0.50) / 0.05)
            + 0.32 * torch.sigmoid((iou - 0.75) / 0.05)
        )

    score_weight = geom[:, :, 1].sqrt()
    change = objective(overlap(geom, delta(geom))) - objective(geom[:, :, 2])
    loc = (score_weight * change).sum(1) / score_weight.sum(1)
    z1 = torch.logit(pos[:, :, 1], eps=1.0e-5)
    z2 = torch.logit(neg[:, :, 1], eps=1.0e-5)
    g = z1 - z2
    a = delta(pos)
    moved = g + (z1 - PIVOT) * a[:, :, 4] - (z2 - PIVOT) * delta(neg)[:, :, 4]
    trust = torch.sigmoid((overlap(pos, a).detach() - 0.5) / 0.05)
    rank = ((F.softplus(-g) - F.softplus(-moved)) * trust).mean(1)
    return loc, rank


def run(root, device):
    start = perf_counter()
    with np.load(root / "anonymous.npz", allow_pickle=False) as f:
        tables = {k: f[k] for k in f.files}
    names = sorted(set(k.rsplit("_", 1)[0] for k in tables))
    n = len(names) * len(SEEDS)
    batches = [sample(tables, names, d, device) for d in DOMAINS]
    idx = torch.arange(n, device=device)[:, None]
    v = torch.zeros((n, 3, 5), device=device, requires_grad=True)
    opt = torch.optim.Adam([v], lr=0.045)
    trace = []
    for step in range(STEPS):
        opt.param_groups[0]["lr"] = 0.045 * (
            0.1 + 0.9 * np.cos(np.pi * step / (2 * STEPS)) ** 2
        )
        opt.zero_grad(set_to_none=True)
        theta = params(v)
        improvements = [gains(b, theta, idx) for b in batches]

        def pool(pair):
            x = torch.stack(pair, dim=0)
            # Encourage gains in the more difficult domain without letting
            # a single sparse stratum dominate all of the gradient.
            return 0.45 * x.mean(0) - 0.55 * 0.003 * (
                torch.logsumexp(-x / 0.003, dim=0) - np.log(2.0)
            )

        geom = pool([z[0] for z in improvements])
        rank = pool([z[1] for z in improvements])
        penalty = 0.005 * v[:, :, :4].square().mean((1, 2)) + 0.0015 * v[
            :, :, 4
        ].square().mean(1)
        loss = (penalty - geom - 0.25 * rank).sum()
        loss.backward()
        opt.step()
        if step % 40 == 0 or step == STEPS - 1:
            trace.append([step + 1, float(loss.detach())])
            print(trace[-1], flush=True)
    rules = params(v).detach().cpu().numpy().reshape(len(names), len(SEEDS), 3, 5)
    report = {
        "input_sha256": hashlib.sha256(
            (root / "anonymous.npz").read_bytes()
        ).hexdigest(),
        "device": device,
        "gpu": torch.cuda.get_device_name() if device == "cuda" else None,
        "torch": str(torch.__version__),
        "steps": STEPS,
        "seeds": SEEDS,
        "trace": trace,
        "seconds": perf_counter() - start,
        "experts": {k: rules[i].tolist() for i, k in enumerate(names)},
    }
    (root / "result.json").write_text(
        json.dumps(report, allow_nan=False, indent=2) + "\n"
    )


if __name__ == "__main__":
    run(Path.cwd(), "cuda")
