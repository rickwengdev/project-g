"""Recover a compressed operator in a shared low-rank input metric."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch
from torch import nn

if __package__:
    from ... import solver, torch_delta, trust
    from . import surgery
else:
    import solver
    import surgery
    import torch_delta
    import trust


ARMS = (
    "original",
    "naive",
    "ols",
    "ridge",
    "adam",
    "plain_mean",
    "plain_joint",
    "plain_bound",
    "white_mean",
    "white_joint",
    "white_ball",
    "white_radial",
    "white_bound_mean",
    "white_bound",
)
VIEW_NAMES = ("clean", "flip", "tone")


def center(x):
    return x - x.mean(1, keepdim=True)


def normalize(u):
    x = u.permute(0, 3, 1, 2).float() / 255
    a = x.new_tensor([0.485, 0.456, 0.406])[None, :, None, None]
    b = x.new_tensor([0.229, 0.224, 0.225])[None, :, None, None]
    return (x - a) / b


def views(x):
    return x, x.flip(-1), x * 0.8 + 0.15


@torch.no_grad()
def collect(m, k, samples, device):
    data = []
    for i in range(3):
        z, skip = [], []
        for u in samples.split(32):
            x = views(normalize(u.to(device)))[i]
            a, r = surgery.prefix(m, k, x)
            z.append(a.contiguous())
            skip.append(r.contiguous())
        data.append((torch.cat(z), torch.cat(skip)))
    return data


class Output(nn.Module):
    def __init__(self, tail, base):
        super().__init__()
        self.weight = nn.Parameter(torch.zeros_like(base))
        self.tail = tail

    def forward(self, x, projected, skip):
        return center(self.tail(projected + x @ self.weight, skip))


@dataclass
class Data:
    x: torch.Tensor
    skip: torch.Tensor
    target: torch.Tensor
    gram: torch.Tensor
    xy: torch.Tensor
    error: float

    @torch.no_grad()
    def ratio(self, d):
        large = d.double()
        return float((large * (self.gram @ large - 2 * self.xy)).sum()) / self.error

    @torch.no_grad()
    def constraints(self, basis):
        n, k, d = basis.shape
        scaled = basis.transpose(0, 1).reshape(k, n * d).double()
        product = (self.gram @ scaled).reshape(k, n, d).transpose(0, 1).flatten(1)
        vectors = basis.flatten(1).double()
        h = (2 / self.error) * (vectors @ product.T)
        g = (2 / self.error) * (vectors @ self.xy.flatten())
        return ((h + h.T) * 0.5).cpu().numpy(), g.cpu().numpy()


def choose(activations, w, k):
    x = activations.flatten(0, 1)
    stat = x.double().square().sum(0) * w.double().square().sum(1)
    group = w.shape[0] // 12 if k == "vit_b_16" else 1
    totals = stat.reshape(-1, group).sum(1)
    keep = (
        totals.argsort(descending=True, stable=True)[: len(totals) // 2].sort().values
    )
    return (keep[:, None] * group + torch.arange(group, device=x.device)).flatten()


def loss(tail, samples, w):
    return torch.stack(
        [(center(tail(x @ w, skip)) - y).square().sum() for x, skip, y in samples]
    )


@torch.no_grad()
def prepare(data, tail, w, ids, fit):
    clean = w[ids].contiguous()
    fitting = []
    others = [[], []]
    window = (len(data[0][0]) - fit) // 2
    if window < 1 or len(data[0][0]) != fit + 2 * window:
        raise ValueError("Need two reserved equal checks")
    for x, r in data:
        before = x @ w
        expected = center(tail(before, r))
        z = x[:, :, ids].contiguous()
        flat = z[:fit].flatten(0, 1).double()
        difference = (before[:fit] - z[:fit] @ clean).flatten(0, 1).double()
        fitting.append(
            (
                z[:fit],
                r[:fit],
                expected[:fit],
                flat.T @ flat,
                flat.T @ difference,
                before[:fit],
            )
        )
        for j, part in enumerate((slice(fit, fit + window), slice(fit + window, None))):
            others[j].append((z[part], r[part], expected[part]))
    gram = sum(v[3] for v in fitting)
    rhs = sum(v[4] for v in fitting)
    unit = gram.diag().mean()
    if not unit > 0:
        raise ValueError("Zero input covariance")

    def factor(ridge):
        return torch.linalg.cholesky(
            gram
            + ridge * unit * torch.eye(len(gram), device=gram.device, dtype=gram.dtype)
        )

    strong = factor(0.001)
    ols = clean + torch.cholesky_solve(rhs, factor(1.0e-10)).float()
    ridge = clean + torch.cholesky_solve(rhs, strong).float()
    # Penalty is relative to the average input energy, so the basis keeps
    # the overall scale of the underlying operator.
    transform = (
        torch.linalg.solve_triangular(
            strong.T,
            torch.eye(len(gram), device=gram.device, dtype=gram.dtype),
            upper=True,
        )
        * unit.sqrt()
    )
    records = []
    for a, b, c, h, _, u in fitting:
        residual = u.flatten(0, 1).double() - a.flatten(0, 1).double() @ ols.double()
        yy = float(residual.square().sum())
        if not yy > 1.0e-20:
            raise ArithmeticError("No reconstruction loss to normalize")
        records.append(Data(a, b, c, h, a.flatten(0, 1).double().T @ residual, yy))
    return clean, ols, ridge, transform.float(), records, others


def space(tail, base, data, T, n, rank):
    examples = []
    for r in data:
        x = r.x[:n]
        examples.append(
            torch_delta.Scenario(
                (x if T is None else x @ T, x @ base, r.skip[:n]), r.target[:n]
            )
        )
    p = torch_delta.Linearization(
        Output(tail, base).eval(), examples, "weight", rank=rank
    )
    if p.h is None:
        raise ArithmeticError("Missing task signal")
    basis = p.basis.T.contiguous().reshape(-1, *base.shape)
    if T is not None:
        basis = T @ basis
    h, g = p.h, p.g
    b, a = map(np.stack, zip(*(r.constraints(basis) for r in data), strict=True))
    joint = solver.solve(h, g)
    bounded = trust.solve(h, g, b, a, 0.05)
    coefficients = {
        "mean": solver.reference(h, g),
        "joint": joint.delta,
        "bound": bounded.delta,
    }
    info = {"joint": joint.audit(), "bound": bounded.audit(), "rank": len(basis)}
    if T is not None:
        other = trust.solve(
            h.mean(0, keepdims=True), g.mean(0, keepdims=True), b, a, 0.05
        )
        coefficients.update(
            ball=solver.reference(h, g, "ball"),
            bound_mean=other.delta,
            radial=joint.delta * trust.radius(joint.delta, b, a, np.full(len(b), 0.05)),
        )
        info["bound_mean"] = other.audit()
    items = {}
    for key, v in coefficients.items():
        coeff = torch.as_tensor(v, dtype=basis.dtype, device=basis.device)
        items[key] = (coeff @ basis.flatten(1)).reshape_as(base)
    return items, info


def adam(tail, base, data, n, steps):
    with torch.enable_grad():
        w = nn.Parameter(base.clone())
        opt = torch.optim.Adam([w], lr=float(base.square().mean().sqrt()) * 0.025)
        cases = [(z.x[:n], z.skip[:n], z.target[:n]) for z in data]
        ref = loss(tail, cases, base).clamp_min(1.0e-20)
        for _ in range(steps):
            opt.zero_grad(set_to_none=True)
            value = (loss(tail, cases, w) / ref).mean()
            value.backward()
            opt.step()
    return w.detach() - base


@torch.no_grad()
def select(tail, base, data, checks, d, limited):
    if not torch.isfinite(d).all():
        raise ValueError("Invalid proposal")
    d = d * min(1.0, float(0.2 * base.norm() / d.norm().clamp_min(1.0e-20)))
    if limited:
        d = d * 0.9995
    held = loss(tail, checks[0], base).double().clamp_min(1.0e-20)
    best = 1.0
    chosen = 0.0
    result = base
    trials = []
    for rate in (1.0, 0.5, 0.25, 0.125):
        w = base + d * rate
        costs = [z.ratio(w - base) for z in data]
        ratio = (loss(tail, checks[0], w).double() / held).cpu().tolist()
        trials.append({"step": rate, "extra_layer": costs, "output_ratio": ratio})
        if max(ratio) < best - 1.0e-7 and (not limited or max(costs) <= 0.05 + 1.0e-8):
            best, chosen, result = max(ratio), rate, w
    probe = []
    if chosen > 0:
        probe = (
            (
                loss(tail, checks[1], result).double()
                / loss(tail, checks[1], base).double().clamp_min(1.0e-20)
            )
            .cpu()
            .tolist()
        )
        if max(probe) >= 1.0 - 1.0e-7:
            result, chosen = base, 0.0
    actual = [z.ratio(result - base) for z in data]
    if limited and max(actual) > 0.05 + 1.0e-8:
        raise ArithmeticError("Calibration cap exceeded")
    return result, {"step": chosen, "trials": trials, "witness": probe, "cost": actual}


def recover(model, key, calib, *, fit=768, n=128, rank=12, steps=25):
    w = surgery.weight(model, key)
    tail = surgery.Tail(model, key).eval().requires_grad_(False)
    data = collect(model, key, calib, w.device)
    ids = choose(data[0][0][:fit], w, key)
    clean, base, ridge, T, records, checks = prepare(data, tail, w, ids, fit)
    del data
    result = {"naive": clean, "ols": base, "ridge": ridge}
    info = {
        "original_width": len(w),
        "width": len(base),
        "views": VIEW_NAMES,
        "fits": {},
    }

    def attach(a, update):
        limited = a.endswith(("radial", "bound", "bound_mean"))
        result[a], info["fits"][a] = select(
            tail, base, records, checks, update, limited
        )

    attach("adam", adam(tail, base, records, n, steps))
    for name, t in [("plain", None), ("white", T)]:
        candidates, audit = space(tail, base, records, t, n, rank)
        info[name] = audit
        for a, d in candidates.items():
            attach(name + "_" + a, d)
        del candidates
    if set(result) != set(ARMS[1:]):
        raise ValueError("Unexpected arms")
    return ids, result, info
