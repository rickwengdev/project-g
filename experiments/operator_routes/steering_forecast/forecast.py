"""Closed-form mean response of GPT-2 small to a constant residual push, and the steered passes that test it."""

import json
import os
from pathlib import Path

for name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ.setdefault(name, "2")

import numpy as np
import torch
from torch.nn import functional as F

from experiments.operator_routes.common import gpt2

torch.set_num_threads(2)
HERE = Path(__file__).parent
ROOT = HERE.parents[2]
CACHE = ROOT / "data/operator_routes/steering_forecast"
REPORT = ROOT / "reports/operator_routes/steering_forecast"
WIDTH, HEADS, BLOCKS, LENGTH, QUERIES = 768, 12, 12, 64, 63
NODES, WEIGHTS = np.polynomial.hermite_e.hermegauss(24)
NODES = torch.tensor(NODES)
WEIGHTS = torch.tensor(WEIGHTS / np.sqrt(2 * np.pi))


def tokens(part):
    split, rows = json.loads((HERE / "blocks.json").read_text())[part]
    return gpt2.token_blocks(split, max(rows) + 1, LENGTH)[rows]


def center(x):
    return x - x.mean(-1, keepdim=True)


def rms(x):
    return center(x).square().mean(-1).sqrt()


def gelu(h):
    return F.gelu(h, approximate="tanh")


def embed(net, ids):
    return net.wte[ids] + net.wpe[: ids.shape[1]]


def attention(block, x):
    """Attention pattern and per-head output before the output matrix."""
    b, n, _ = x.shape
    q, k, v = (block.ln_1(x) @ block.attn_c_attn_w + block.attn_c_attn_b).split(WIDTH, 2)
    q, k, v = (z.view(b, n, HEADS, -1).transpose(1, 2) for z in (q, k, v))
    score = (q @ k.transpose(-1, -2) / 8).masked_fill(~torch.ones(n, n, dtype=torch.bool, device=x.device).tril(), -torch.inf)
    pattern = score.softmax(-1)
    return pattern, pattern @ v


@torch.inference_mode()
def sequence_statistics(net, ids, batch=32):
    """One row per sequence of every average the forecast needs, for all blocks, positions >= 1."""
    out = []
    for part in ids.split(batch):
        x, rows = embed(net, part), []
        for block in net.h:
            pattern, z = attention(block, x)
            inverse = 1 / rms(x)
            mixed = z.transpose(1, 2).flatten(2) @ block.attn_c_proj_w + block.attn_c_proj_b
            mid = x + mixed
            pre = block.ln_2(mid) @ block.mlp_c_fc_w + block.mlp_c_fc_b
            act = pre[:, 1:].double()
            rows.append(dict(
                kappa=(pattern[:, :, 1:] * inverse[:, None, None]).sum(-1).mean(2),
                sink=pattern[:, :, 1:, 0].mean(2),
                head=z[:, :, 1:].mean(2),
                inverse_1=inverse[:, 1:].mean(1), inverse_2=(1 / rms(mid))[:, 1:].mean(1),
                attention=mixed[:, 1:].mean(1), entry=center(x)[:, 1:].mean(1), middle=center(mid)[:, 1:].mean(1),
                pre=act.mean(1), square=act.square().mean(1)))
            x = mid + gelu(pre) @ block.mlp_c_proj_w + block.mlp_c_proj_b
        out.append({k: torch.stack([r[k] for r in rows], 1).double() for k in rows[0]})
    return {k: torch.cat([o[k] for o in out]) for k in out[0]}


def pool(stats, rows=slice(None)):
    """Statistics of a set of sequences; every entry keeps the block as its first axis."""
    s = {k: v[rows].mean(0) for k, v in stats.items()}
    n = len(stats["pre"][rows]) * QUERIES
    s["sd"] = ((s["square"] - s["pre"].square()) * n / (n - 1)).clamp_min(0).sqrt()
    s["scale_1"], s["scale_2"] = 1 / s["inverse_1"], 1 / s["inverse_2"]
    return s


class Forecast:
    """prop(st, d): the push d carried through blocks S..11 with frozen attention and Gaussian neurons."""

    def __init__(self, net):
        self.blocks = [{k: v.detach().cpu().double() for k, v in b.state_dict().items()} for b in net.h]

    @staticmethod
    def ratio(scale, mean, push):
        return (scale**2 + 2 * (push @ mean) / WIDTH + push.square().sum(-1) / WIDTH).clamp_min(1e-6).sqrt() / scale

    @staticmethod
    def expected(mean, sd):
        return gelu(mean[..., None] + sd[..., None] * NODES) @ WEIGHTS

    def __call__(self, s, push, start):
        d = push.double()
        for i in range(start, BLOCKS):
            w = self.blocks[i]
            value, out = w["attn_c_attn_w"][:, 2 * WIDTH :], w["attn_c_proj_w"]
            c = center(d)
            r = self.ratio(s["scale_1"][i], s["entry"][i], c)[:, None]
            z = ((c * w["ln_1.weight"]) @ value).view(-1, HEADS, WIDTH // HEADS) * s["kappa"][i][:, None]
            fixed = (w["attn_c_attn_b"][2 * WIDTH :] + w["ln_1.bias"] @ value) @ out + w["attn_c_proj_b"]
            d = d + z.flatten(1) @ out / r + (1 / r - 1) * (s["attention"][i] - fixed)
            c = center(d)
            r = self.ratio(s["scale_2"][i], s["middle"][i], c)[:, None]
            bias = w["mlp_c_fc_b"] + w["ln_2.bias"] @ w["mlp_c_fc_w"]
            shift = (c * w["ln_2.weight"]) @ w["mlp_c_fc_w"] / s["scale_2"][i] / r
            new = self.expected(bias + (s["pre"][i] - bias) / r + shift, s["sd"][i] / r)
            d = d + (new - self.expected(s["pre"][i], s["sd"][i])) @ w["mlp_c_proj_w"]
        return d


@torch.inference_mode()
def entry(net, ids, start):
    x = embed(net, ids)
    for block in net.h[:start]:
        x = block(x)
    return x


@torch.inference_mode()
def finish(net, x, start):
    for block in net.h[start:]:
        x = block(x)
    return x


@torch.inference_mode()
def steer(net, x, pushes, start):
    """Per-sequence mean change of the final residual, positions >= 1: pushes x sequences x 768."""
    base = finish(net, x, start)
    return torch.stack([(finish(net, x + d, start) - base)[:, 1:].mean(1).cpu() for d in pushes.to(x)])


def directions(net, states, unit, kinds, seed):
    """Centred pushes of length `unit`: isotropic, difference of two token states, unembedding row."""
    rng = np.random.default_rng(seed)
    table = center(net.wte.cpu() - net.wte.cpu().mean(0))
    out = []
    for kind in kinds:
        if kind == "isotropic":
            d = torch.tensor(rng.standard_normal(WIDTH), dtype=torch.float32)
        elif kind == "difference":
            a, b = rng.choice(len(states), 2, replace=False)
            d = states[a] - states[b]
        else:
            d = table[rng.integers(20000)]
        out.append(center(d) / center(d).norm() * unit)
    return torch.stack(out)


class NextToken:
    """KL(true || estimate) between next-token laws after adding a mean shift to stored final residuals."""

    def __init__(self, net, rows):
        self.gain, self.table = net.ln_f.weight, net.wte.T
        self.rows = center(rows.to(self.gain))
        self.base = (self.rows * self.gain) @ self.table
        self.bias = net.ln_f.bias @ self.table

    @torch.inference_mode()
    def law(self, shifts):
        v = center(shifts.to(self.rows))[:, None]
        scale = ((self.rows + v).square().mean(-1, keepdim=True) + 1e-5).sqrt()
        return ((self.base + (v * self.gain) @ self.table) / scale + self.bias).log_softmax(-1)

    def __call__(self, truth, estimates):
        p = self.law(truth[None])
        return (p.exp() * (p - self.law(estimates))).sum(-1).mean(-1).cpu()
