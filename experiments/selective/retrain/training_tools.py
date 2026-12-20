"""Optional moving average for networks with tied BN parameters."""

from __future__ import annotations

from copy import deepcopy

import torch


def make_ema(net):
    """Use the unwrapped trainable module, before any distributed wrappers."""
    ema = deepcopy(net).requires_grad_(False).eval()
    ema._audit_state()
    return ema


@torch.no_grad()
def update_ema(ema, net, decay):
    """Blend each distinct floating tensor once and copy integer BN counters."""
    if not 0 <= decay <= 1 or ema is net or ema.clean != net.clean:
        raise ValueError("Incompatible EMA inputs")
    if ema.training or any(p.requires_grad for p in ema.parameters()):
        raise ValueError("EMA target must be a non-trainable evaluation copy")
    for dest, src in (
        (ema.named_parameters(), net.named_parameters()),
        (ema.named_buffers(), net.named_buffers()),
    ):
        for (ka, a), (kb, b) in zip(dest, src, strict=True):
            if ka != kb or a.shape != b.shape or a.device != b.device:
                raise ValueError("EMA model mismatch")
            if a.is_floating_point():
                a.lerp_(b.detach().to(a.dtype), 1.0 - decay)
            else:
                a.copy_(b)
    return ema
