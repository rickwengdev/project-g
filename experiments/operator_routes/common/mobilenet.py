"""MobileNetV3 in plain torch, parameter names identical to the public checkpoints."""

from pathlib import Path

import torch
from torch import nn

ROOT = Path(__file__).resolve().parents[3]
FILES = {
    "large": ROOT / "data/universal_delta/mobilenet_v3_large-5c1a4163.pth",
    "small": ROOT / "data/universal_delta/mobilenet_v3_small-047dcff4.pth",
}
R, H = nn.ReLU, nn.Hardswish
# kernel, expanded, out, squeeze-excite, activation, stride
LARGE = [
    (3, 16, 16, 0, R, 1), (3, 64, 24, 0, R, 2), (3, 72, 24, 0, R, 1),
    (5, 72, 40, 1, R, 2), (5, 120, 40, 1, R, 1), (5, 120, 40, 1, R, 1),
    (3, 240, 80, 0, H, 2), (3, 200, 80, 0, H, 1), (3, 184, 80, 0, H, 1), (3, 184, 80, 0, H, 1),
    (3, 480, 112, 1, H, 1), (3, 672, 112, 1, H, 1),
    (5, 672, 160, 1, H, 2), (5, 960, 160, 1, H, 1), (5, 960, 160, 1, H, 1),
]
SMALL = [
    (3, 16, 16, 1, R, 2), (3, 72, 24, 0, R, 2), (3, 88, 24, 0, R, 1),
    (5, 96, 40, 1, H, 2), (5, 240, 40, 1, H, 1), (5, 240, 40, 1, H, 1),
    (5, 120, 48, 1, H, 1), (5, 144, 48, 1, H, 1),
    (5, 288, 96, 1, H, 2), (5, 576, 96, 1, H, 1), (5, 576, 96, 1, H, 1),
]


def divisible(v, d=8):
    n = max(d, int(v + d / 2) // d * d)
    return n + d if n < 0.9 * v else n


def unit(a, b, k, s=1, groups=1, act=None):
    layers = [
        nn.Conv2d(a, b, k, s, (k - 1) // 2, groups=groups, bias=False),
        nn.BatchNorm2d(b, eps=0.001, momentum=0.01),
    ]
    return nn.Sequential(*layers, *([act()] if act else []))


class Squeeze(nn.Module):
    def __init__(self, c):
        super().__init__()
        self.fc1 = nn.Conv2d(c, divisible(c // 4), 1)
        self.fc2 = nn.Conv2d(divisible(c // 4), c, 1)

    def forward(self, x):
        s = x.mean((2, 3), keepdim=True)
        return x * nn.functional.hardsigmoid(self.fc2(torch.relu(self.fc1(s))))


class Block(nn.Module):
    def __init__(self, a, k, e, out, se, act, s):
        super().__init__()
        self.skip = s == 1 and a == out
        parts = [unit(a, e, 1, act=act)] if e != a else []
        parts.append(unit(e, e, k, s, e, act))
        if se:
            parts.append(Squeeze(e))
        parts.append(unit(e, out, 1))
        self.block = nn.Sequential(*parts)

    def forward(self, x):
        y = self.block(x)
        return x + y if self.skip else y


class MobileNetV3(nn.Module):
    def __init__(self, table, wide, hidden):
        super().__init__()
        layers, c = [unit(3, 16, 3, 2, act=H)], 16
        for k, e, o, se, act, s in table:
            layers.append(Block(c, k, e, o, se, act, s))
            c = o
        layers.append(unit(c, wide, 1, act=H))
        self.features = nn.Sequential(*layers)
        self.classifier = nn.Sequential(
            nn.Linear(wide, hidden), H(), nn.Dropout(0.2), nn.Linear(hidden, 1000)
        )

    def forward(self, x):
        return self.classifier(self.features(x).mean((2, 3)))


def load(size):
    net = MobileNetV3(*((LARGE, 960, 1280) if size == "large" else (SMALL, 576, 1024)))
    net.load_state_dict(torch.load(FILES[size], map_location="cpu", weights_only=True), strict=True)
    return net.eval().requires_grad_(False)
