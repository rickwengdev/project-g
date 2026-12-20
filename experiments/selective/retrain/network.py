"""Differentiable reconstruction of the pinned 640px three-scale ONNX detector.

No upstream model implementation or pickle is imported. The clean constructor
also works from the isolated, weight-free plan produced by yv2_schema.py.
"""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import onnx
import torch
from torch import nn

if __package__:
    from . import yv2_schema as schema
else:
    import yv2_schema as schema

ANCHORS = schema.ANCHORS
STRIDES = schema.STRIDES
SIZES = tuple(640 // s for s in STRIDES)
EPS = 0.001
MOMENTUM = 0.03


def _bn(c):
    return nn.BatchNorm2d(c, eps=EPS, momentum=MOMENTUM)


class ConvSiLU(nn.Module):
    """A released Conv-SiLU pair. Scratch training restores a foldable pre-SiLU BN."""

    def __init__(self, ci, co, k, stride, clean):
        super().__init__()
        self.conv = nn.Conv2d(ci, co, k, stride, k // 2, bias=not clean)
        self.bn = _bn(co) if clean else nn.Identity()
        self.act = nn.SiLU()

    def forward(self, x):
        return self.act(self.bn(self.conv(x)))

    @torch.no_grad()
    def fused(self):
        if isinstance(self.bn, nn.Identity):
            return self.conv.weight.detach(), self.conv.bias.detach()
        b = self.bn
        # Do this once on CPU at export. All train-time computations stay in torch.
        gamma, beta, mean, var = (
            a.detach().cpu().double()
            for a in (b.weight, b.bias, b.running_mean, b.running_var)
        )
        if (var < 0).any():
            raise ValueError("Negative running variance")
        scale = gamma * torch.rsqrt(var + b.eps)
        k = self.conv.weight.detach().cpu().double() * scale[:, None, None, None]
        return k.float(), (beta - scale * mean).float()


class Focus(nn.Module):
    def __init__(self, clean):
        super().__init__()
        self.conv = ConvSiLU(12, 32, 3, 1, clean)

    def forward(self, x):
        return self.conv(
            torch.cat(
                (
                    x[..., ::2, ::2],
                    x[..., 1::2, ::2],
                    x[..., ::2, 1::2],
                    x[..., 1::2, 1::2],
                ),
                dim=1,
            )
        )


class Bottleneck(nn.Module):
    def __init__(self, c, skip, clean):
        super().__init__()
        self.cv1 = ConvSiLU(c, c, 1, 1, clean)
        self.cv2 = ConvSiLU(c, c, 3, 1, clean)
        self.skip = skip

    def forward(self, x):
        y = self.cv2(self.cv1(x))
        return x + y if self.skip else y


class C3(nn.Module):
    def __init__(self, ci, co, count, skip, clean):
        super().__init__()
        h = co // 2
        self.cv1 = ConvSiLU(ci, h, 1, 1, clean)
        self.cv2 = ConvSiLU(ci, h, 1, 1, clean)
        self.cv3 = ConvSiLU(h * 2, co, 1, 1, clean)
        self.m = nn.Sequential(*(Bottleneck(h, skip, clean) for _ in range(count)))

    def forward(self, x):
        return self.cv3(torch.cat((self.m(self.cv1(x)), self.cv2(x)), dim=1))


class SPP(nn.Module):
    def __init__(self, clean):
        super().__init__()
        self.cv1 = ConvSiLU(512, 256, 1, 1, clean)
        self.m = nn.ModuleList(nn.MaxPool2d(k, 1, k // 2) for k in (5, 9, 13))
        self.cv2 = ConvSiLU(1024, 512, 1, 1, clean)

    def forward(self, x):
        h = self.cv1(x)
        return self.cv2(torch.cat([h] + [layer(h) for layer in self.m], dim=1))


class Join(nn.Module):
    def forward(self, x, y):
        return torch.cat((x, y), dim=1)


class DepthwiseResidual(nn.Module):
    def __init__(self, c):
        super().__init__()
        self.fn = nn.Sequential(nn.Conv2d(c, c, 3, 1, 1, groups=c), nn.SiLU(), _bn(c))

    def forward(self, x):
        return self.fn(x) + x


def _branch(channels, patch):
    # Unlike the folded backbone, these BNs follow the nonlinearity.
    return nn.Sequential(
        nn.Conv2d(channels, channels, patch, patch),
        nn.SiLU(),
        _bn(channels),
        nn.Sequential(
            DepthwiseResidual(channels),
            nn.Conv2d(channels, channels, 1),
            nn.SiLU(),
            _bn(channels),
        ),
    )


class MultiSEAM(nn.Module):
    """Three spatial patch scales plus the identity stream drive a dynamic channel gate."""

    def __init__(self, c):
        super().__init__()
        self.DCovN0 = _branch(c, 6)
        self.DCovN1 = _branch(c, 7)
        self.DCovN2 = _branch(c, 8)
        self.fc = nn.Sequential(
            nn.Linear(c, c // 16, bias=False),
            nn.ReLU(),
            nn.Linear(c // 16, c, bias=False),
            nn.Sigmoid(),
        )

    def forward(self, x):
        a = self.DCovN0(x).mean((2, 3))
        b = self.DCovN1(x).mean((2, 3))
        c = self.DCovN2(x).mean((2, 3))
        gate = self.fc((a + b + c + x.mean((2, 3))) * 0.25).exp()
        return x * gate[:, :, None, None]


class Detect(nn.Module):
    def __init__(self, clean, faces, cls):
        super().__init__()
        self.m = nn.ModuleList(nn.Conv2d(c, 18, 1) for c in (128, 256, 512))
        if clean:
            if not (0 < faces < min(SIZES) ** 2 and 0 < cls < 1):
                raise ValueError("Invalid scratch detection priors")
            with torch.no_grad():
                for edge, conv in zip(SIZES, self.m, strict=True):
                    b = conv.bias.view(3, 6)
                    b.zero_()
                    # Heuristics in grid units, independent of the released head.
                    b[:, 4] = math.log(faces / (edge * edge - faces))
                    b[:, 5] = math.log(cls / (1.0 - cls))

    def forward(self, maps):
        return [self.m[i](maps[i]) for i in range(3)]


def _architecture(clean, faces, cls):
    def up():
        return nn.Upsample(scale_factor=2, mode="nearest")

    return nn.ModuleList(
        [
            Focus(clean),  # 0
            ConvSiLU(32, 64, 3, 2, clean),
            C3(64, 64, 1, True, clean),
            ConvSiLU(64, 128, 3, 2, clean),
            C3(128, 128, 3, True, clean),
            ConvSiLU(128, 256, 3, 2, clean),
            C3(256, 256, 3, True, clean),
            ConvSiLU(256, 512, 3, 2, clean),
            SPP(clean),  # 8
            C3(512, 512, 1, False, clean),
            ConvSiLU(512, 256, 1, 1, clean),
            up(),
            Join(),
            C3(512, 256, 1, False, clean),
            ConvSiLU(256, 128, 1, 1, clean),
            up(),
            Join(),
            C3(256, 128, 1, False, clean),
            ConvSiLU(128, 64, 1, 1, clean),
            up(),
            Join(),
            C3(128, 64, 1, False, clean),  # 21
            ConvSiLU(64, 64, 3, 2, clean),
            Join(),
            C3(128, 128, 1, False, clean),  # 24
            ConvSiLU(128, 128, 3, 2, clean),
            Join(),
            C3(256, 256, 1, False, clean),  # 27
            MultiSEAM(64),
            ConvSiLU(64, 128, 1, 1, clean),
            MultiSEAM(128),
            ConvSiLU(128, 256, 1, 1, clean),
            MultiSEAM(256),
            ConvSiLU(256, 512, 1, 1, clean),
            Detect(clean, faces, cls),  # 34
        ]
    )


def native_outputs(raw):
    """ONNX output order. Raw heads remain differentiable throughout decoding."""
    if len(raw) != 3:
        raise ValueError("Expected three feature scales")
    batch = raw[0].shape[0]
    logits = []
    boxes = []
    for i, (head, edge, stride) in enumerate(zip(raw, SIZES, STRIDES, strict=True)):
        if tuple(head.shape) != (batch, 18, edge, edge):
            raise ValueError("Invalid 4/8/16 raw head shape")
        q = head.reshape(batch, 3, 6, edge, edge).permute(0, 1, 3, 4, 2)
        logits.append(q)
        p = q.float().sigmoid()
        axis = torch.arange(edge, dtype=p.dtype, device=p.device)
        y, x = torch.meshgrid(axis, axis, indexing="ij")
        grid = torch.stack((x, y), dim=-1)
        center = (p[..., :2] * 2.0 - 0.5 + grid) * stride
        wh = (p[..., 2:4] * 2.0).square() * p.new_tensor(ANCHORS[i]).reshape(
            1, 3, 1, 1, 2
        )
        boxes.append(torch.cat((center, wh, p[..., 4:]), dim=-1).reshape(batch, -1, 6))
    return [torch.cat(boxes, dim=1), *logits]


class Network(nn.Module):
    """Clean mode uses no trained values. Non-clean mode starts in eval for parity.

    PyTorch supports any positive batch at 640. The deployed source graph
    remains batch one. Export uses BN running estimates, never per-batch data.
    """

    def __init__(self, source, clean=False, *, faces=8.0, cls=0.99):
        super().__init__()
        if not isinstance(clean, bool):
            raise TypeError("clean must be a bool")
        self.source = Path(source).resolve()
        self.clean = clean
        self._plan, values = schema.extract(self.source, clean=clean)
        self._slots, self._aliases, _, _ = schema.describe(self._plan)
        self.model = _architecture(clean, faces, cls)
        self._tie_bn()
        self._pair_names = tuple(
            k for k, m in self.named_modules() if isinstance(m, ConvSiLU)
        )
        if len(self._pair_names) != 68:
            raise ValueError("Unexpected foldable layer count")
        self._audit_state()
        if clean:
            if values:
                raise ValueError("Clean initialization encountered trained values")
        else:
            self._load_source(values)
        self.train(clean)

    def _tie_bn(self):
        # Keep all 25 original Identity aliases. Do not silently export only
        # one of several independently optimized copies of the same initializer.
        for dst, src in self._aliases.items():
            mod, attr = dst.rsplit(".", 1)
            setattr(self.get_submodule(mod), attr, self.get_parameter(src))

    def _apply(self, fn, recurse=True):
        result = super()._apply(fn, recurse=recurse)
        self._tie_bn()
        return result

    def _audit_state(self):
        state = self.state_dict()
        expected = {}
        for key in [*self._slots, *self._aliases]:
            shape = self._slots[self._aliases.get(key, key)]
            if key in schema.LINEARS:
                expected[schema.LINEARS[key]] = shape[::-1]
            else:
                expected[key] = shape
        if self.clean:
            for name in self._pair_names:
                shape = expected.pop(name + ".conv.bias")
                for suffix in ("weight", "bias", "running_mean", "running_var"):
                    expected[name + ".bn." + suffix] = shape
        for name, mod in self.named_modules():
            if isinstance(mod, nn.BatchNorm2d):
                expected[name + ".num_batches_tracked"] = ()
        mismatch = set(expected).symmetric_difference(state)
        if mismatch:
            raise ValueError("Unexpected state: " + str(sorted(mismatch)[:5]))
        for key, shape in expected.items():
            if tuple(state[key].shape) != shape:
                raise ValueError("Unexpected tensor shape for " + key)
        for dst, src in self._aliases.items():
            if self.get_parameter(dst) is not self.get_parameter(src):
                raise ValueError("Original graph aliases must stay tied")

    @torch.no_grad()
    def _load_source(self, values):
        state = self.state_dict()
        if set(values) != set(self._slots):
            raise ValueError("Incomplete full-model weights")
        for key, a in values.items():
            if key.endswith(".running_var") and (a < 0).any():
                raise ValueError("Negative variance")
            if key in schema.LINEARS:
                a = a.T
            state[schema.LINEARS.get(key, key)].copy_(torch.from_numpy(a.copy()))

    def features(self, x):
        if x.ndim != 4 or tuple(x.shape[1:]) != (3, 640, 640) or x.shape[0] < 1:
            raise ValueError("Expected nonempty [B,3,640,640] RGB input")
        m = self.model
        a = m[2](m[1](m[0](x)))
        b = m[4](m[3](a))
        c = m[6](m[5](b))
        d = m[10](m[9](m[8](m[7](c))))
        e = m[14](m[13](m[12](m[11](d), c)))
        f = m[18](m[17](m[16](m[15](e), b)))
        p2 = m[21](m[20](m[19](f), a))
        p3 = m[24](m[23](m[22](p2), f))
        p4 = m[27](m[26](m[25](p3), e))
        return [m[29](m[28](p2)), m[31](m[30](p3)), m[33](m[32](p4))]

    def forward(self, x):
        return self.model[34](self.features(x))

    def native(self, x):
        return native_outputs(self(x))

    @torch.no_grad()
    def export(self, path):
        """Restore every mutable initializer into the original ONNX graph, atomically."""
        self._audit_state()
        state = self.state_dict()
        for name in self._pair_names:
            w, b = self.get_submodule(name).fused()
            state[name + ".conv.weight"] = w
            state[name + ".conv.bias"] = b
        graph = onnx.load_model_from_string(self._plan)
        written = set()
        for entry in graph.graph.initializer:
            key = entry.name
            if key in schema.ANCHOR_NAMES:
                continue
            src = state[schema.LINEARS.get(key, key)].detach().cpu().float()
            if key in schema.LINEARS:
                src = src.T
            arr = np.asarray(src.contiguous().numpy(), dtype="<f4")
            if arr.shape != self._slots[key] or not np.isfinite(arr).all():
                raise ValueError("Invalid exported tensor " + key)
            if key.endswith(".running_var") and (arr < 0).any():
                raise ValueError("Negative running variance")
            entry.raw_data = arr.tobytes()
            written.add(key)
        if written != set(self._slots):
            raise ValueError("Incomplete export")
        onnx.checker.check_model(graph)
        return schema.write_bytes(
            path, graph.SerializeToString(deterministic=True), self.source
        )
