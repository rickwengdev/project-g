"""Source-only robust transport. Inputs are nine anonymous real-valued columns per box."""

import hashlib
import json
import time
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

DOMAINS = ("wider", "ufdd")
SEED = 920703
PIVOT = float(np.log(0.05 / 0.95))


def sample(table, rng, device):
    """Batched runs per seed. Positive and negative from the same domain."""
    a = torch.from_numpy(table).to(device)
    n = len(table)
    pos = np.flatnonzero(table[:, 2] >= 0.5)
    neg = np.flatnonzero(table[:, 2] < 0.5)
    if min(len(pos), len(neg)) < 1:
        raise ValueError("Insufficient pairs")

    def draw(ids):
        return torch.as_tensor(
            np.stack([r.choice(ids, 4096) for r in rng]), device=device
        )

    geom = draw(np.flatnonzero(table[:, 2] > 0.30))
    return a[geom], a[draw(pos)], a[draw(neg)]


def parts(v, limit):
    # Bound each update and shrink ranking slope only. The best scale retains
    # its stock confidence. A box under the original gate cannot be resurrected.
    geom = limit * torch.tanh(v[:, :, :4])
    slope = 0.05 * torch.tanh(v[:, :, 4])
    slope = slope - slope.amax(1, keepdim=True)
    return torch.cat([geom, slope.unsqueeze(-1)], 2)


def quality(x, delta):
    # Inclusive pixel convention in units of the predicted width / height.
    p = x[:, :, 3:5]
    gt = x[:, :, 5:7]
    half = 0.5 * (x[:, :, 7:9] + p)
    new = 0.5 * (torch.exp(delta[:, :, 2:4]) + p)
    center = delta[:, :, :2]
    lo = torch.maximum(center - new, gt - half)
    hi = torch.minimum(center + new, gt + half)
    inter = (hi - lo).clamp_min(0).prod(2)
    return inter / (4 * (new.prod(2) + half.prod(2)) - inter).clamp_min(1.0e-6)


def gain(delta, batch, rows):
    g, pos, neg = batch
    d = delta[rows, g[:, :, 0].long()]
    iou = quality(g, d)
    prev = g[:, :, 2]

    def loc(q):
        return 0.20 * q + 0.80 * torch.sigmoid((q - 0.50) / 0.047)

    wt = g[:, :, 1].sqrt()
    improvement = ((loc(iou) - loc(prev)) * wt).sum(1) / wt.sum(1)
    # Pairwise reliability. For positive boxes, the detached, updated IoU
    # downweights borderline matches that the current correction would spoil.
    a, b = pos[:, :, 1], neg[:, :, 1]
    za, zb = torch.logit(a, eps=1.0e-5), torch.logit(b, eps=1.0e-5)
    dp = delta[rows, pos[:, :, 0].long()]
    dn = delta[rows, neg[:, :, 0].long()]
    y = za - zb
    shifted = y + dp[:, :, 4] * (za - PIVOT) - dn[:, :, 4] * (zb - PIVOT)
    conf = torch.sigmoid((quality(pos, dp).detach() - 0.5) / 0.05)
    ordering = ((F.softplus(-y) - F.softplus(-shifted)) * conf).mean(1)
    return improvement, ordering


def run(root, device):
    t = time.monotonic()
    with np.load(root / "anonymous.npz", allow_pickle=False) as f:
        records = {d: f[d] for d in DOMAINS}
    seeds = [SEED + i for i in range(5)]
    rng = [np.random.default_rng(i) for i in seeds]
    train = [sample(records[d], rng, device) for d in DOMAINS]
    n = len(seeds)
    rows = torch.arange(n, device=device)[:, None]
    limit = torch.tensor([0.035, 0.035, 0.08, 0.08], device=device)
    result = {
        "device": device,
        "gpu": torch.cuda.get_device_name() if device == "cuda" else None,
        "seeds": seeds,
        "torch": str(torch.__version__),
        "source_count": {k: len(v) for k, v in records.items()},
        "input_sha256": hashlib.sha256(
            (root / "anonymous.npz").read_bytes()
        ).hexdigest(),
        "steps": 128,
        "rules": {},
    }
    for mode in ["zero", "pooled", "wider_only"]:
        v = torch.zeros((n, 3, 5), device=device, requires_grad=True)
        opt = torch.optim.Adam([v], lr=0.06)
        history = []
        for step in range(128):
            opt.param_groups[0]["lr"] = 0.06 * (
                0.1 + 0.9 * np.cos(step * np.pi / 256) ** 2
            )
            opt.zero_grad(set_to_none=True)
            theta = parts(v, limit)
            improvements = [gain(theta, batch, rows) for batch in train]

            def reduce(x):
                if mode == "wider_only":
                    return x[0]
                if mode == "pooled":
                    return x.mean(0)
                return -0.002 * (torch.logsumexp(-x / 0.002, dim=0) - np.log(2))

            geom = reduce(torch.stack([z[0] for z in improvements]))
            rank = reduce(torch.stack([z[1] for z in improvements]))
            penalty = 0.003 * v[:, :, :4].square().mean((1, 2)) + 0.0008 * v[
                :, :, 4
            ].square().mean(1)
            loss = (penalty - geom - 0.25 * rank).sum()
            loss.backward()
            opt.step()
            if step in [0, 31, 63, 95, 127]:
                history.append([step + 1, float(loss.detach())])
        rules = parts(v, limit).detach().cpu().numpy()
        result["rules"][mode] = {
            "theta": np.median(rules, axis=0).tolist(),
            "resamples": rules.tolist(),
            "trace": history,
        }
        print(mode, history[-1], flush=True)
    result["seconds"] = time.monotonic() - t
    (root / "result.json").write_text(
        json.dumps(result, allow_nan=False, indent=2) + "\n"
    )


if __name__ == "__main__":
    run(Path.cwd(), "cuda")
