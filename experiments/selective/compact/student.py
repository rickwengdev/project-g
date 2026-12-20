"""Build a physically narrowed DAG using only unlabelled feature moments."""

from collections import defaultdict

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

if __package__:
    from .graph import export, fit_width, size_tables
else:
    from graph import export, fit_width, size_tables


def view(a):
    return torch.from_numpy(np.array(a, copy=True)).float()


def stacked(conv):
    out = nn.Conv2d(conv[0].shape[1], len(conv[1]), conv[0].shape[2], bias=True)
    with torch.no_grad():
        out.weight.copy_(view(conv[0]))
        out.bias.copy_(view(conv[1]))
    return out


def moment(x):
    t = x.permute(0, 2, 3, 1).reshape(-1, x.shape[1])
    step = max(1, len(t) // (64 * len(x)))
    return t[::step][: 64 * len(x)].float()


class Observe:
    """Uncentred covariance fits the incoming map. BN recovers the affine mean."""

    def __init__(self):
        self.totals = defaultdict(int)
        self.sums = defaultdict(int)
        self.square = defaultdict(int)
        self.cross = defaultdict(int)

    def record(self, i, x, before=None):
        y = moment(x)
        self.totals[i] += len(y)
        self.cross[i] = self.cross[i] + y.T @ y
        if before is not None:
            z = moment(before)
            self.sums[i] = self.sums[i] + z.sum(0)
            self.square[i] = self.square[i] + z.square().sum(0)

    def stats(self, i):
        m = self.sums[i] / self.totals[i]
        v = self.square[i] / self.totals[i] - m.square()
        return m, v.clamp_min(1.0e-5).sqrt()


class Network(nn.Module):
    def __init__(self, steps, body, heads, taps):
        super().__init__()
        self.layout = steps
        self.plan = []
        self.body = nn.ModuleDict({str(i): v for i, v in body.items()})
        self.readouts = nn.ModuleList([r for i, r in heads])
        self.parents = [i for i, r in heads]
        self.taps = taps
        for i, (op, src, ksp) in enumerate(steps):
            self.plan.append((i, op, src, ksp, body.get(i)))

    def forward(self, x, observe=None, features=False):
        cache = []
        signals = {}
        for i, op, src, (k, s, p), layer in self.plan:
            v = x if src[0] < 0 else cache[src[0]]
            pre = None
            if op == "Conv":
                pre = layer(v)
                y = F.silu(pre)
            elif op == "Concat":
                y = torch.cat([cache[j] for j in src], dim=1)
            elif op == "MaxPool":
                y = F.max_pool2d(v, k, s, p)
            elif op == "Resize":
                y = F.interpolate(v, scale_factor=2, mode="nearest")
            else:
                raise ValueError(op)
            if observe is not None:
                observe.record(i, y, pre)
            if features and i in self.taps:
                signals[i] = y
            cache.append(y)
        pred = [m(cache[i]) for m, i in zip(self.readouts, self.parents, strict=True)]
        return pred, signals

    @torch.no_grad()
    def export(self, dest):
        def get(x):
            return x.detach().cpu().float().numpy()

        convs = {}
        for i, m in self.body.items():
            if isinstance(m, nn.Sequential):
                c, n = m
                scale = n.weight / torch.sqrt(n.running_var + n.eps)
                b = n.bias - scale * n.running_mean
                w = scale[:, None, None, None] * c.weight
            else:
                w, b = m.weight, m.bias
            convs[int(i)] = (get(w), get(b))
        heads = [
            (i, (get(m.weight), get(m.bias)))
            for i, m in zip(self.parents, self.readouts, strict=True)
        ]
        export(self.layout, convs, heads, dest)


def teacher(spec, taps):
    steps, convs, heads = spec
    body = {}
    for i, pair in convs.items():
        _k, s, p = steps[i][2]
        c = stacked(pair)
        c.stride, c.padding = (s, s), (p, p)
        body[i] = c
    return (
        Network(steps, body, [(i, stacked(wb)) for i, wb in heads], taps)
        .eval()
        .requires_grad_(False)
    )


def importance(spec):
    # Propagate expected squared next-layer column mass across tensor concatenations.
    steps, convs, heads = spec
    shape = size_tables(*spec[:2])
    energy = {k: np.zeros(c, "d") for k, (c, h) in shape.items()}

    def add(k, w):
        col = np.square(w).sum((0, 2, 3))
        energy[k] += col / max(1.0e-10, col.mean())

    for j, (w, b) in convs.items():
        normalized = w / np.sqrt(
            np.square(w).sum((1, 2, 3), keepdims=True).clip(1.0e-10)
        )
        add(steps[j][1][0], normalized)
    for j, (w, b) in heads:
        add(j, w)
    for i in reversed(range(len(steps))):
        op, inputs, _ = steps[i]
        if op == "Concat":
            start = 0
            for j in inputs:
                n = shape[j][0]
                energy[j] += energy[i][start : start + n]
                start += n
        elif op != "Conv":
            energy[inputs[0]] += energy[i]
    return energy


def choose(cov, weight, quota):
    """Pivot a Cholesky basis, combining residual variance with fan-out sensitivity."""
    c = len(cov)
    if quota == c:
        return np.arange(c)
    # Make selection on CPU. Block iterations avoid one launch per channel.
    a = cov.copy()
    d = a.diagonal().copy().clip(0)
    score = (weight / (weight.mean() + 1.0e-9) + 0.02) ** 0.75
    chosen = []
    for i in range(0, quota, 12):
        n = min(quota - i, 12)
        z = a.diagonal().copy().clip(0) ** 0.65 * (d + 1.0e-9) ** 0.35 * score
        z[chosen] = -np.inf
        idx = np.argsort(-z, kind="stable")[:n]
        chosen.extend(idx.tolist())
        col = a[:, idx]
        g = a[np.ix_(idx, idx)]
        a -= col @ np.linalg.solve(
            g + np.eye(n) * max(1.0e-10, np.trace(g) * 1.0e-5 / n), col.T
        )
    return np.sort(chosen)


def mapping(cov, keep):
    c = len(cov)
    if len(keep) == c:
        return None
    g = cov[keep][:, keep].contiguous()
    reg = (0.003 * g.diag().mean()).clamp_min(1.0e-7)
    g.diagonal().add_(reg)
    result = torch.linalg.solve(g, cov[keep])
    result[:, keep] = torch.eye(len(keep), device=cov.device)
    return result


def project(w, basis, rows=None):
    if rows is not None:
        w = w[rows]
    if basis is None:
        return w
    return (w.permute(0, 2, 3, 1) @ basis.T).permute(0, 3, 1, 2).contiguous()


@torch.no_grad()
def student(spec, taps, obs, goal, device):
    steps, convs, heads = spec
    shape = size_tables(steps, convs)
    cost, dims = fit_width(*spec, goal)
    scores = importance(spec)
    keep = {-1: torch.arange(3, device=device)}
    basis = {-1: None}
    body = {}
    # Only maps consumed directly by a convolution need an inverse.
    needed = {steps[i][1][0] for i in convs} | {src for src, _ in heads}
    for i, (op, src, (kernel, stride, pad)) in enumerate(steps):
        if op == "Conv":
            choose_id = choose(
                (obs.cross[i] / obs.totals[i]).double().cpu().numpy(),
                scores[i],
                dims[i],
            )
            keep[i] = torch.as_tensor(choose_id, device=device)
            mean, std = obs.stats(i)
            c = nn.Conv2d(
                dims[src[0]], dims[i], kernel, stride, pad, bias=False, device=device
            )
            n = nn.BatchNorm2d(dims[i], eps=1.0e-4, momentum=0.06, device=device)
            w = project(view(convs[i][0]).to(device), basis[src[0]], keep[i])
            c.weight.copy_(
                w / w.flatten(1).norm(dim=1).clamp_min(0.05)[:, None, None, None]
            )
            n.bias.copy_(mean[keep[i]])
            n.weight.copy_(std[keep[i]])
            body[i] = nn.Sequential(c, n)
        elif op == "Concat":
            shift = 0
            ids = []
            for j in src:
                ids.append(shift + keep[j])
                shift += shape[j][0]
            keep[i] = torch.cat(ids)
        else:
            keep[i] = keep[src[0]]
        if i in needed:
            basis[i] = mapping(obs.cross[i] / obs.totals[i], keep[i])
    outputs = []
    for src, (w, b) in heads:
        v = project(view(w).to(device), basis[src])
        outputs.append((src, stacked((v.cpu().numpy(), b)).to(device)))
    net = Network(steps, body, outputs, taps).to(
        device, memory_format=torch.channels_last
    )
    return net, keep, cost


def loss(student_pred, teacher_pred, student_taps, teacher_taps, ids, ratio):
    feat = []
    for i, v in student_taps.items():
        a = teacher_taps[i].index_select(1, ids[i]).float()
        b = v.float()
        # Normalize by teacher activation energy for each channel; near-constant
        # channels have capped influence. Use only sampled spatial positions.
        step = max(1, a.shape[2] // 40)
        a = a[:, :, ::step, ::step]
        b = b[:, :, ::step, ::step]
        den = a.square().mean((0, 2, 3)).clamp_min(0.02)
        feat.append(((b - a).square().mean((0, 2, 3)) / den).mean())
    feature = torch.stack(feat).mean()
    foreground = []
    regression = []
    confidence = []
    background = []

    def shapes(z):
        batch, _, h, w = z.shape
        return (
            z.float().reshape(batch, 3, 6, h, w).permute(0, 1, 3, 4, 2).reshape(-1, 6)
        )

    for sy, ty in zip(student_pred, teacher_pred, strict=True):
        s, t = shapes(sy), shapes(ty)
        p = t[:, 4].sigmoid() * t[:, 5].sigmoid()
        wt = p.square() + 0.25 * p
        wt = wt / wt.sum().clamp_min(1.0)
        foreground.append(((s[:, 4] - t[:, 4]).square() * wt).sum())
        regression.append(((s[:, :4] - t[:, :4]).square().mean(1) * wt).sum())
        bce = F.binary_cross_entropy_with_logits(
            s[:, 4], t[:, 4].sigmoid(), reduction="none"
        )
        hard = (s[:, 4].sigmoid() - t[:, 4].sigmoid()).detach().abs()
        confidence.append((bce * (hard + 0.02)).sum() / (p.sum() + 2.0))
        background.append(
            (s[:, 4] - t[:, 4]).square().mean()
            + 0.15 * (s[:, 5] - t[:, 5]).square().mean()
        )

    def avg(x):
        return torch.stack(x).mean()

    a, b, c, d = map(avg, (foreground, regression, confidence, background))
    target = 0.15 * a + 3 * b + 1.4 * c + 0.025 * d
    return (1.6 - ratio) * feature + (0.2 + 0.8 * ratio) * target, torch.stack(
        [feature, a, b, c, d]
    ).detach()
