"""Metal moment reductions via PyTorch. Supports unmasked, 1D inference only."""

from functools import lru_cache

import torch
from torch import nn

from .data import HERE


@lru_cache
def shader(groups, positions, heads, width):
    constants = f"#define G {groups}\n#define P {positions}\n#define H {heads}\n#define D {width}\n"
    # Include Metal headers before short local macros to keep them out of the SDK.
    source = (HERE / "mixer.metal").read_text()
    return torch.mps.compile_shader(
        source.replace("using namespace metal;", "using namespace metal;\n" + constants)
    )


class MetalMixer(nn.Module):
    def __init__(self, layer):
        super().__init__()
        source = layer.source if layer.mode == "anchored" else layer
        if len(source.shape) != 1 or layer.mode not in ("cross", "equal", "anchored"):
            raise ValueError("Only one-dimensional paired blocks are supported")
        self.h = source.heads
        self.n = source.shape[0]
        self.g = len(source.adj)
        self.p = self.n // (self.g * 2)
        self.d = source.out.in_features // self.h
        if self.d not in (4, 8, 16) or self.n != 2 * self.g * self.p or self.g < 3:
            raise ValueError("Unsupported geometry")
        self.fn = shader(self.g, self.p, self.h, self.d)
        self.kv, self.out = source.kv, source.out
        beta = (
            layer.raw.detach().cpu().tanh()
            if layer.mode == "anchored"
            else torch.full((self.h,), float(layer.mode == "cross"))
        )
        self.register_buffer("strength", beta.to("mps"))

    def forward(self, x):
        if torch.is_grad_enabled():
            raise RuntimeError("Use inference_mode")
        if (
            x.device.type != "mps"
            or x.dtype != torch.float32
            or x.shape[1:] != (self.n, self.h * self.d)
        ):
            raise ValueError("Expected MPS [batch,length,channels] float32")
        b = len(x)
        if b == 0 or x.numel() > 2**28:
            raise ValueError("Invalid size")
        z = self.kv(x).contiguous()
        if z.dtype != torch.float32:
            raise ValueError("Autocast not supported")
        s = x.new_empty((b, self.g * 2, self.h, 4 + 2 * self.d))
        out = x.new_empty(x.shape)
        self.fn.moments(z, s, threads=b * self.g * 2 * self.h)
        total = s.sum(1).contiguous()
        self.fn.combine(z, s, total, self.strength, out, threads=b * self.g * self.h)
        return self.out(out)
