"""Parity of PyTorch training view and both dense deployment exports."""

import json
from pathlib import Path

import numpy as np
import torch

from experiments.budget.study import inspect
from experiments.budget.yolo.common import prepare
from experiments.frontier.runtime import Session
from experiments.l4.common import development

from .graph import export, read
from .student import Observe, loss, student, teacher

BASE = Path(__file__).resolve().parents[3]
ROOT = BASE / "data/selective/compact"
OUT = BASE / "reports/selective/compact"
SRC = BASE / "data/l4/anchors/y7.onnx"
TAPS = [4, 11, 24, 37, 61, 75, 86, 99, 112, 113, 114, 115]


def run():
    torch.set_num_threads(3)
    torch.manual_seed(144)
    spec = read(SRC)
    net = teacher(spec, TAPS)
    obs = Observe()
    frames = [prepare(im)[0] for d, k, im, gt in development("fit", 2)]
    x = torch.from_numpy(np.concatenate(frames))
    with torch.no_grad():
        y, f = net(x, obs, True)

    def compare(path, y):
        targets = Session("y7", 640, False, file=path).run(frames[0])
        return [
            float(
                np.abs(
                    v[0]
                    .detach()
                    .numpy()
                    .reshape(1, 3, 6, z.shape[2], z.shape[3])
                    .transpose(0, 1, 3, 4, 2)
                    - z
                ).max()
            )
            for v, z in zip(y, targets, strict=True)
        ]

    export(*spec, ROOT / "full.onnx")
    r = {"original": compare(SRC, y), "simplified": compare(ROOT / "full.onnx", y)}
    print(r, flush=True)
    small, ids, cost = student(spec, TAPS, obs, 24_000_000_000, "cpu")
    s, v = small(x, features=True)
    l, parts = loss(s, y, v, f, ids, 0.25)
    print("loss", float(l.detach()), parts, flush=True)
    l.backward()
    assert all(torch.isfinite(p.grad).all() for p in small.parameters())
    nn = [n for n in small.modules() if isinstance(n, torch.nn.BatchNorm2d)]
    for n in nn:
        n.momentum = 1.0
    with torch.no_grad():
        small(x)
        small.eval()
        compact, _ = small(x)
        path = ROOT / "check.onnx"
        small.export(path)
        r["pruned"] = compare(path, compact)
    r["cost"] = inspect(path)
    assert r["cost"]["conv_mac"] == cost <= 24_000_000_000
    r["control_only"] = True
    print(r)
    assert max(r["original"] + r["simplified"] + r["pruned"]) < 0.002
    (OUT / "parity.json").write_text(json.dumps(r, indent=2) + "\n")


if __name__ == "__main__":
    run()
