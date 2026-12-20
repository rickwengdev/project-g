"""Cross-validated residual mixer for grouped, non-causal recognition features."""

from __future__ import annotations

import torch
from torch import Tensor, nn


def simplex(a: Tensor, b: Tensor, c: Tensor, u: Tensor, v: Tensor):
    """Minimize a*x^2 + 2*b*x*y + c*y^2 - 2*u*x - 2*v*y on x,y>=0, x+y<=1.

    Requires a positive definite 2x2 Hessian. Use the free minimizer if it lies
    in the first quadrant, otherwise the better of two non-negative axis optima.
    If this solution exceeds the budget, the simplex edge must be active.
    """
    det = (a * c - b.square()).clamp_min(torch.finfo(a.dtype).tiny)
    x = (c * u - b * v) / det
    y = (a * v - b * u) / det
    free = (x >= 0) & (y >= 0)
    x0 = u.relu() / a
    y0 = v.relu() / c
    choose_x = x0 * u >= y0 * v
    x = torch.where(free, x, x0 * choose_x)
    y = torch.where(free, y, y0 * (~choose_x))
    excess = (x + y) > 1
    edge = ((u - v + c - b) / (a + c - 2 * b).clamp_min(torch.finfo(a.dtype).tiny)).clamp(0, 1)
    return torch.stack((torch.where(excess, edge, x), torch.where(excess, 1 - edge, y)), dim=-1)


def fit_gate(near: Tensor, far: Tensor, values: Tensor, rho=0.075, margin=0.02):
    """Per fold/head. Tensor layout is B, block, fold, position, head, channel."""
    dims = (3, 5)

    def dot(x, y):
        return (x * y).sum(dims)

    energy = dot(values, values)
    scale = energy + dot(near, near) + dot(far, far) + 1e-6
    reg = rho * scale
    a, c = dot(near, near) + reg, dot(far, far) + reg
    return simplex(
        a, dot(near, far), c, dot(near, values) - margin * energy, dot(far, values) - margin * energy
    )


def predictions(k: Tensor, v: Tensor, adj: Tensor, mask: Tensor, ridge: float):
    """Affine fit per head on disjoint neighbors and all other non-target blocks."""
    # The sufficient statistics are [count, sum k, sum k², sum v, sum k*v].
    width = v.shape[-1]
    valid = mask[..., None, None]
    k = torch.where(valid, k, 0.0)
    v = torch.where(valid, v, 0.0)
    n = valid.sum((2, 3)).to(k).expand(-1, -1, k.shape[-2], 1)
    s = torch.cat([n, k.sum((2, 3)), k.square().sum((2, 3)), v.sum((2, 3)), (k * v).sum((2, 3))], -1)
    # Each row of adj contains bounded-degree neighbors; sentinel G pads short rows.
    pool = torch.cat((s, torch.zeros_like(s[:, :1])), 1)
    local = pool[:, adj].sum(2)
    distant = s.sum(1, keepdim=True) - s - local

    def predict(stats):
        count, sx, sxx, sy, sxy = stats.split([1, 1, 1, width, width], -1)
        denom = count.clamp_min(1)
        mean = sx / denom
        bias = sy / denom
        slope = (sxy / denom - mean * bias) / ((sxx / denom - mean.square()).clamp_min(0) + ridge)
        result = bias[:, :, None, None] + (k - mean[:, :, None, None]) * slope[:, :, None, None]
        return torch.where(valid & (count > 0)[:, :, None, None], result, 0.0)

    return predict(local), predict(distant), v


def mix(k: Tensor, v: Tensor, adj: Tensor, mask: Tensor, mode="cross", ridge=0.1):
    """Return context and applied coefficients. 'cross' never scores a fold on itself."""
    near, far, values = predictions(k, v, adj, mask, ridge)
    if mode == "equal":
        gates = values.new_full((*values.shape[:3], values.shape[4], 2), 0.5)
    else:
        gates = fit_gate(near, far, values)
        if mode == "cross":
            gates = gates.flip(2)
        elif mode != "self":
            raise ValueError("Expected cross, self or equal")
    a, b = gates.unbind(-1)
    return a[:, :, :, None, :, None] * near + b[:, :, :, None, :, None] * far, gates


def layout(shape: tuple[int, ...], block: int):
    """Contiguous chunks for sequences; square tiles for images. Two parity folds."""
    if len(shape) not in (1, 2) or block <= 0 or block % 2 or any(n < block or n % block for n in shape):
        raise ValueError("Use 1D/2D sizes divisible by an even block side")
    h, w = (1, shape[0]) if len(shape) == 1 else shape
    rows, cols = (1 if h == 1 else h // block), w // block
    order = []
    neighbors = []
    for r in range(rows):
        for c in range(cols):
            cells = [
                (y, x)
                for y in (range(r * block, (r + 1) * block) if h != 1 else (0,))
                for x in range(c * block, (c + 1) * block)
            ]
            order.extend(y * w + x for fold in (0, 1) for y, x in cells if (x + y) % 2 == fold)
            neighbors.append(
                [
                    i * cols + j
                    for i, j in ((r - 1, c), (r + 1, c), (r, c - 1), (r, c + 1))
                    if 0 <= i < rows and 0 <= j < cols
                ]
            )
    g = len(neighbors)
    if g < 3:
        raise ValueError("Need at least three blocks")
    degree = max(map(len, neighbors))
    return torch.tensor(order), torch.tensor([a + [g] * (degree - len(a)) for a in neighbors])


class CrossValidatedMixer(nn.Module):
    """Input [B, *shape, C], optional Boolean valid [B, *shape]. Returns a residual update."""

    def __init__(self, dim, shape, block, heads=4, mode="cross"):
        super().__init__()
        if heads <= 0 or dim % heads:
            raise ValueError("channels must be divisible by heads")
        order, adj = layout(tuple(shape), block)
        self.register_buffer("order", order)
        self.register_buffer("inverse", order.argsort())
        self.register_buffer("adj", adj)
        self.shape = tuple(shape)
        self.heads = heads
        self.mode = mode
        self.kv = nn.Linear(dim, heads + dim, bias=False)
        self.out = nn.Linear(dim, dim, bias=False)

    def forward(self, x, valid=None):
        n, g, h = x.shape[0], len(self.adj), self.heads
        if tuple(x.shape[1:-1]) != self.shape:
            raise ValueError("Unexpected spatial shape")
        if valid is None:
            valid = torch.ones(x.shape[:-1], device=x.device, dtype=torch.bool)
        if valid.dtype != torch.bool or valid.shape != x.shape[:-1]:
            raise ValueError("Expected boolean mask matching input sites")
        x = torch.where(valid.unsqueeze(-1), x, 0.0)
        z = (
            self.kv(x)
            .flatten(1, -2)
            .index_select(1, self.order)
            .reshape(n, g, 2, -1, h, x.shape[-1] // h + 1)
        )
        m = valid.flatten(1).index_select(1, self.order).reshape(n, g, 2, -1)
        # Accumulate small moments in float32 even under autocast. Keep doubles for gradcheck.
        data = z.float() if z.dtype in (torch.float16, torch.bfloat16) else z
        y, _ = mix(data[..., :1].tanh(), data[..., 1:], self.adj, m, self.mode)
        y = y.reshape(n, -1, x.shape[-1]).index_select(1, self.inverse).reshape_as(x)
        return self.out(y.to(z.dtype))
