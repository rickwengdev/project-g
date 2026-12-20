"""Compiled CPU inference path for unpadded equal, cross and anchored mixers."""

import ctypes as ct
import sys
from functools import lru_cache

import numpy as np
import torch
from torch import nn

from .data import ROOT


@lru_cache
def load():
    path = ROOT / ".native" / ("libpacked.dylib" if sys.platform == "darwin" else "libpacked.so")
    fn = ct.CDLL(str(path)).packed
    fn.argtypes = [ct.c_void_p] * 4 + [ct.c_int] * 6 + [ct.c_void_p] * 2
    fn.restype = ct.c_int
    return fn


class Packed(nn.Module):
    """Inference snapshot. Rebuild after training or changing the source weights."""

    def __init__(self, layer):
        super().__init__()
        source = layer.source if layer.mode == "anchored" else layer
        if layer.mode not in ("anchored", "equal", "cross"):
            raise ValueError("Unsupported variant")
        self.source = layer
        self.proj, self.out = source.kv, source.out
        self.h = source.heads
        self.shape = source.shape
        self.n = int(np.prod(self.shape))
        self.d = source.out.in_features // self.h
        self.order = source.order.detach().cpu().numpy().astype(np.int32)
        self.adj = source.adj.detach().cpu().numpy().astype(np.int32)
        self.g = len(self.adj)
        if not (
            self.d in (4, 8, 16)
            and self.adj.ndim == 2
            and self.g >= 3
            and self.adj.shape[1] > 0
            and self.n % (2 * self.g) == 0
            and self.order.shape == (self.n,)
            and np.array_equal(np.sort(self.order), np.arange(self.n))
            and 0 <= self.adj.min()
            and self.adj.max() <= self.g
        ):
            raise ValueError("Invalid layout or head width")
        self.order.setflags(write=False)
        self.adj.setflags(write=False)
        self.beta = None
        if layer.mode == "cross":
            self.beta = np.ones(self.h, dtype=np.float32)
        elif layer.mode == "anchored":
            self.beta = layer.raw.detach().cpu().float().tanh().numpy().copy()
        self.fn = load()

    def forward(self, x, valid=None):
        if torch.is_grad_enabled():
            raise RuntimeError("Inference only")
        if (
            x.device.type != "cpu"
            or x.dtype != torch.float32
            or x.shape[1:-1] != self.shape
            or x.shape[-1] != self.h * self.d
        ):
            raise ValueError("Expected unpadded channels-last FP32 CPU input with matching shape")
        if valid is not None:
            return self.source(x, valid)
        b = len(x)
        if not 0 < b * self.n * self.h * (self.d + 1) < 2**31:
            raise ValueError("Input dimensions exceed kernel limits")
        kv = self.proj(x).contiguous().view(b, self.n, self.h, self.d + 1)
        if kv.dtype != torch.float32:
            raise ValueError("Disable autocast for packed inference")
        k = kv[..., 0].tanh().contiguous()
        out = torch.empty(x.shape, dtype=torch.float32, device=x.device)
        status = self.fn(
            k.data_ptr(),
            kv.data_ptr(),
            self.order.ctypes.data,
            self.adj.ctypes.data,
            b,
            self.g,
            self.n // (2 * self.g),
            self.h,
            self.d,
            self.adj.shape[1],
            self.beta.ctypes.data if self.beta is not None else None,
            out.data_ptr(),
        )
        if status:
            raise RuntimeError(f"Packed backend error {status}")
        return self.out(out)
