"""Task-trained deviations from the uniform dual-support affine predictor."""

import torch
from torch import nn
from torch.nn import functional as F

from experiments.cvrm.operator import fit_gate, predictions
from experiments.cvrm.train import Backbone


class AnchoredMixer(nn.Module):
    """Reuse the original projections, token order and adjacency exactly."""

    def __init__(self, source, mode):
        super().__init__()
        self.mode = mode
        self.source = source
        if mode == "anchored":
            self.raw = nn.Parameter(torch.zeros(source.heads))

    def forward(self, x, mask=None):
        m = self.source
        if x.shape[1:-1] != m.shape:
            raise ValueError("Unexpected input shape")
        if mask is None:
            mask = torch.ones_like(x[..., 0], dtype=torch.bool)
        if mask.shape != x.shape[:-1] or mask.dtype != torch.bool:
            raise ValueError("Mask must be boolean and match sites")
        b, g, h = len(x), len(m.adj), m.heads
        proj = m.kv(torch.where(mask[..., None], x, 0.0)).flatten(1, -2).index_select(1, m.order)
        z = proj.reshape(b, g, 2, -1, h, 1 + x.shape[-1] // h)
        z = z.float() if z.dtype in (torch.float16, torch.bfloat16) else z
        ok = mask.flatten(1).index_select(1, m.order).reshape(b, g, 2, -1)
        k = z[..., :1].tanh()
        if self.mode == "mean":
            k = torch.zeros_like(k)
        near, far, v = predictions(k, z[..., 1:], m.adj, ok, 0.1)
        if self.mode == "near":
            out = near
        elif self.mode == "far":
            out = far
        elif self.mode == "mean":
            out = (near + far) * 0.5
        elif self.mode == "anchored":
            gates = fit_gate(near, far, v).flip(2)
            # Signed extrapolation permits reversal of an unhelpful gate. For
            # beta < 0 the sum may exceed 1; the original witness bound does not apply.
            alpha = 0.5 + self.raw.tanh()[:, None] * (gates - 0.5)
            a, beta = alpha.unbind(-1)
            out = a.unsqueeze(3).unsqueeze(-1) * near + beta.unsqueeze(3).unsqueeze(-1) * far
        else:
            raise ValueError(self.mode)
        return m.out(
            out.reshape(b, -1, x.shape[-1]).index_select(1, m.inverse).reshape_as(x).to(proj.dtype)
        )


class KernelAttention(nn.Module):
    """Positive ELU+1 linear attention with the same projections as SDPA."""

    def __init__(self, base):
        super().__init__()
        self.qkv, self.proj, self.heads = base.qkv, base.proj, base.heads

    def forward(self, x):
        q, k, v = (
            self.qkv(x).view(len(x), -1, 3, self.heads, x.shape[-1] // self.heads).permute(2, 0, 3, 1, 4)
        )
        q, k = F.elu(q) + 1, F.elu(k) + 1
        numerator = q @ (k.transpose(-1, -2) @ v)
        denominator = q @ k.sum(2).unsqueeze(-1)
        return self.proj((numerator / denominator.clamp_min(1e-6)).transpose(1, 2).reshape_as(x))


def classifier(shape, channels, classes, mode, width):
    if mode == "mamba":
        from mambapy.mamba import MambaBlock, MambaConfig

        net = Backbone(shape, channels, classes, "none", dim=width)
        net.mixer = MambaBlock(MambaConfig(d_model=width, n_layers=1, expand_factor=1, d_state=4))
        net.kind = "mamba"
    elif mode == "linear":
        net = Backbone(shape, channels, classes, "attention", dim=width)
        net.mixer = KernelAttention(net)
        del net.qkv, net.proj
        net.kind = "linear"
    elif mode in {"mean", "near", "far", "anchored"}:
        net = Backbone(shape, channels, classes, "equal", dim=width)
        net.mixer = AnchoredMixer(net.mixer, mode)
    else:
        net = Backbone(shape, channels, classes, mode, dim=width)
    return net
