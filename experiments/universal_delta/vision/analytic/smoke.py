"""Synthetic structural checks for all source architectures. Never uses test weights."""

import gc
import sys

import numpy as np
import torch
from torchvision import models

from ...common import read
from . import analytic_op as op
from .pin_sources import HERE


def run(k):
    model = models.get_model(k, weights=None).eval().requires_grad_(False)
    if k.startswith(("mobilenet", "efficientnet")):
        model.features[-1][1].bias.normal_(0.0, 0.25)
    if k.startswith("resnet"):
        # The untrained 101-layer model has no learned running statistics.
        # Stabilize only synthetic weights to avoid exploding logits.
        for block in model.modules():
            if hasattr(block, "bn3"):
                block.bn3.weight.fill_(0.3)
    if k.startswith("convnext"):
        model.features[-1][-1].layer_scale.fill_(0.04)
    items, m = op.weight_only(model, k)
    assert set(items) == set(op.PURE)
    H = m.shape[0]
    v = np.random.default_rng(394).normal(size=(H, 80))
    gram = v @ v.T + 30 * np.eye(H)
    candidates = op.baseline(
        model, k, gram, (items, m), items["analytic"][0], clean=gram
    )
    assert set(candidates) == set(op.ARMS) - {"original"}
    np.testing.assert_array_equal(items["naive"][1], items["diag"][1])
    data = torch.randn(2, 3, 224, 224)
    checkpoints = op.verify(model, k, op.tensors(candidates, "cpu"), data)
    compiled, details = op.compress(model, k)
    with torch.no_grad():
        idx, w = op.tensors(items, "cpu")["analytic"]
        mirror = op.narrow(model, op.family(k), idx, w)
        torch.testing.assert_close(compiled(data), mirror(data), rtol=0.0, atol=0.0)
    print(
        "passed",
        k,
        details["before"],
        details["after"],
        max(v["max_error"] for v in checkpoints.values()),
        flush=True,
    )


if __name__ == "__main__":
    torch.manual_seed(805129)
    torch.set_num_threads(2)
    for k in sys.argv[1:] or read(HERE / "sources.json")["weights"]:
        print("testing", k, flush=True)
        run(k)
        gc.collect()
