"""CPU inference adapter. The C++ kernel consumes unpermuted spatial tensors."""

import ctypes as ct
import sys
from pathlib import Path

import numpy as np
import torch
from torch import nn


class FusedMixer(nn.Module):
    """Use the exact same projections as the trainable mixer; no backward support."""

    def __init__(self, source):
        super().__init__()
        self.mode = ("cross", "equal", "self").index(source.mode)
        self.shape = source.shape
        self.heads = source.heads
        self.kv, self.out = source.kv, source.out
        order = source.order.detach().cpu().numpy()
        adj = source.adj.detach().cpu().numpy()
        groups = len(adj)
        sites = int(np.prod(self.shape))
        if (
            groups < 3
            or sites % (2 * groups)
            or not np.array_equal(np.sort(order), np.arange(sites))
            or adj.ndim != 2
            or adj.shape[1] < 1
            or adj.min() < 0
            or adj.max() > groups
        ):
            raise ValueError("Invalid grouping")
        for i, row in enumerate(adj):
            real = row[row != groups]
            if i in real or len(set(real)) != len(real):
                raise ValueError("A support must be disjoint and unique")
        self.order = np.ascontiguousarray(order, np.int32)
        self.adj = np.ascontiguousarray(adj, np.int32)
        self.sites = sites
        file = "libcvrm.dylib" if sys.platform == "darwin" else "libcvrm.so"
        path = Path(__file__).resolve().parents[2] / ".native" / file
        self.fn = ct.CDLL(str(path)).cvrm
        self.fn.argtypes = [ct.c_void_p] * 5 + [ct.c_int] * 7 + [ct.c_double] * 3 + [ct.c_void_p] * 2
        self.fn.restype = ct.c_int

    def compute(self, k, v, valid, return_gates=False):
        if torch.is_grad_enabled():
            raise RuntimeError("FusedMixer is inference only. Use torch.inference_mode().")
        batch, g, h = len(v), len(self.adj), self.heads
        p = self.sites // (2 * g)
        d = v.shape[-1]
        if (
            tuple(v.shape) != (batch, self.sites, h, d)
            or tuple(k.shape) != (batch, self.sites, h)
            or tuple(valid.shape) != (batch, *self.shape)
            or k.dtype != torch.float32
            or v.dtype != torch.float32
            or valid.dtype != torch.bool
            or any(a.device.type != "cpu" for a in (k, v, valid))
        ):
            raise ValueError("Expected float32 key/value tensors and boolean CPU site mask")
        if not (
            batch > 0 and d > 0 and v.numel() <= 2**30 and (2 * g + 3) * (4 + 2 * d) + 6 * d < 2**27
        ):
            raise ValueError("Unsupported input size")
        k, v, valid = k.contiguous(), v.contiguous(), valid.contiguous()
        out = torch.empty_like(v)
        gates = (
            torch.empty((batch, g, 2, h, 2), device="cpu", dtype=torch.float32) if return_gates else None
        )
        rc = self.fn(
            k.data_ptr(),
            v.data_ptr(),
            valid.data_ptr(),
            self.order.ctypes.data,
            self.adj.ctypes.data,
            batch,
            g,
            p,
            h,
            d,
            self.adj.shape[1],
            self.mode,
            0.1,
            0.075,
            0.02,
            out.data_ptr(),
            gates.data_ptr() if gates is not None else None,
        )
        if rc:
            raise ValueError("Native argument validation failed")
        return out, gates

    def forward(self, x, valid=None):
        if tuple(x.shape[1:-1]) != self.shape:
            raise ValueError("Unexpected spatial shape")
        if valid is None:
            valid = torch.ones(x.shape[:-1], dtype=torch.bool, device=x.device)
        z = self.kv(torch.where(valid.unsqueeze(-1), x, 0.0)).reshape(len(x), self.sites, self.heads, -1)
        y, _ = self.compute(z[..., 0].tanh(), z[..., 1:], valid)
        return self.out(y.reshape_as(x))
