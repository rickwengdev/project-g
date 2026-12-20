"""Controlled operator comparison, one shared stem and one residual mixer."""

import argparse
import json
import time

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from .data import CACHE
from .operator import CrossValidatedMixer

SEEDS = (137, 281, 523)
TASKS = ("digits", "speech", "activity", "age")
MODES = ("cross", "equal", "self", "conv", "attention", "none")


class Backbone(nn.Module):
    def __init__(self, shape, channels, classes, kind, dim=24, heads=3):
        super().__init__()
        self.kind = kind
        self.heads = heads
        Conv = nn.Conv2d if len(shape) == 2 else nn.Conv1d
        self.stem = nn.Sequential(
            Conv(channels, dim, 3, padding=1), nn.GELU(), Conv(dim, dim, 3, padding=1), nn.GELU()
        )
        self.norm = nn.LayerNorm(dim)
        self.ff = nn.Sequential(
            nn.LayerNorm(dim), nn.Linear(dim, dim * 2), nn.GELU(), nn.Linear(dim * 2, dim)
        )
        self.readout = nn.Sequential(nn.Linear(dim * 5, 48), nn.GELU(), nn.Linear(48, classes))
        if kind == "attention":
            self.qkv = nn.Linear(dim, 3 * dim, bias=False)
            self.proj = nn.Linear(dim, dim, bias=False)
        elif kind == "conv":
            self.local = nn.Sequential(
                Conv(dim, dim, 3, padding=1, groups=dim, bias=False), Conv(dim, dim, 1, bias=False)
            )
        elif kind != "none":
            self.mixer = CrossValidatedMixer(
                dim, shape, 4 if len(shape) == 2 else (10 if shape[0] == 500 else 8), heads, kind
            )

    def forward(self, x):
        y = self.stem(x.movedim(-1, 1)).movedim(1, -1)
        u = self.norm(y)
        if self.kind == "conv":
            y = y + self.local(u.movedim(-1, 1)).movedim(1, -1)
        elif self.kind == "attention":
            q, k, v = (
                self.qkv(u)
                .reshape(len(y), -1, 3, self.heads, y.size(-1) // self.heads)
                .permute(2, 0, 3, 1, 4)
            )
            mix = F.scaled_dot_product_attention(q, k, v)
            y = y + self.proj(mix.transpose(1, 2).reshape_as(y))
        elif self.kind != "none":
            y = y + self.mixer(u)
        y = y + self.ff(y)
        # Keep positional readout and parameterization identical across mixers.
        pool = (
            F.adaptive_avg_pool2d(y.movedim(-1, 1), 2)
            if y.ndim == 4
            else F.adaptive_avg_pool1d(y.movedim(-1, 1), 4)
        )
        return self.readout(torch.cat((pool.flatten(1), y.flatten(1, -2).amax(1)), 1))


def run(task, kind, seed, smoke=False, *, factory=Backbone, destination=CACHE):
    torch.manual_seed(seed)
    with np.load(CACHE / f"input_{task}.npz") as f:
        x, y, z, labels = [torch.from_numpy(f[k]) for k in ("train", "y", "test", "labels")]
    regress = task == "age"
    net = factory(x.shape[1:-1], x.size(-1), 1 if regress else int(y.max() + 1), kind)
    opt = torch.optim.AdamW(net.parameters(), lr=0.003, weight_decay=0.01)
    epochs = {"digits": 18, "ford": 6}.get(task, 10)
    batch = 32 if task == "ford" else 128
    if smoke:
        epochs = 1
        x, y, z, labels = x[:256], y[:256], z[:64], labels[:64]
    if regress:
        mean, sd = y.mean(), y.std()
        y = (y - mean) / sd
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(opt, epochs, eta_min=0.0003)
    generator = torch.Generator().manual_seed(seed)
    start = time.perf_counter()
    for _ in range(epochs):
        for ix in torch.randperm(len(x), generator=generator).split(batch):
            opt.zero_grad(set_to_none=True)
            pred = net(x[ix])
            loss = F.smooth_l1_loss(pred[:, 0], y[ix]) if regress else F.cross_entropy(pred, y[ix])
            loss.backward()
            opt.step()
        schedule.step()
    seconds = time.perf_counter() - start
    net.eval()
    with torch.inference_mode():
        pred = torch.cat([net(b) for b in z.split(batch)])
        if not torch.isfinite(pred).all():
            raise RuntimeError("Nonfinite outputs")
        pred = pred[:, 0] * sd + mean if regress else pred.argmax(1)
        err = (pred - labels).abs() if regress else (pred == labels).float()
    record = {
        "seed": seed,
        "task": task,
        "kind": kind,
        "metric": "mae" if regress else "accuracy",
        "value": err.mean().item(),
        "parameters": sum(x.numel() for x in net.parameters()),
        "train": len(x),
        "test": len(z),
        "epochs": epochs,
        "seconds": round(seconds, 3),
    }
    if not smoke:
        name = destination / f"{task}_{seed}_{kind}"
        np.save(str(name) + ".npy", err.numpy())
        if (kind == "cross" or task == "ford") and seed == SEEDS[0]:
            torch.save(net.state_dict(), str(name) + ".pt")
        name.with_suffix(".json").write_text(json.dumps(record))
    print(record, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--seed", type=int, choices=SEEDS, default=SEEDS[0])
    p.add_argument("--smoke", action="store_true")
    p.add_argument("--ford", action="store_true")
    args = p.parse_args()
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    for task in ("ford",) if args.ford else TASKS:
        for kind in MODES:
            run(task, kind, args.seed, args.smoke)
