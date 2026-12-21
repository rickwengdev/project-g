"""Verify generic offline formulas and on-graph changes before new classification scores."""

import gc
import sys

import numpy as np
import torch
from torchvision import models

from . import analytic_op as op
from . import deploy


def verify(k):
    q = models.get_model(k, weights=None).eval().requires_grad_(False)
    if k.startswith("resnet"):
        for layer in q.modules():
            if hasattr(layer, "bn3"):
                layer.bn3.weight.fill_(0.3)
    if k.startswith(("mobilenet", "efficientnet")):
        q.features[-1][1].bias.normal_(0.0, 0.25)
    if k.startswith("convnext"):
        q.features[-1][-1].layer_scale.fill_(0.1)
    proposals = deploy.candidates(q, k)
    first = op.weight_only(q, k)[0]
    for a in ("analytic", "linear", "naive"):
        for x, y in zip(first[a], proposals[a], strict=True):
            np.testing.assert_array_equal(x, y)
    sample = torch.randn(2, 3, 224, 224)
    tables = op.verify(q, k, op.tensors(proposals, "cpu"), sample)
    peak = max(v["max_error"] for v in tables.values())
    print("checked", k, len(proposals), peak, flush=True)


if __name__ == "__main__":
    torch.manual_seed(601)
    torch.set_num_threads(2)
    for k in sys.argv[1:] or deploy.CHECKPOINTS:
        verify(k)
        gc.collect()
