"""Check structural and identity controls on locally initialized models."""

import gc

import numpy as np
import torch
from torchvision import models

from . import analytic_op as op
from . import controls, launch


def check(k):
    model = models.get_model(k, weights=None).eval().requires_grad_(False)
    kind = op.family(k)
    if kind in ("efficientnet", "mobilenet_v3"):
        model.features[-1][1].bias.normal_(0.0, 0.2)
    if kind == "resnet":
        for layer in model.modules():
            if hasattr(layer, "bn3"):
                layer.bn3.weight.fill_(0.3)
    if kind == "convnext":
        model.features[-1][-1].layer_scale.fill_(0.12)
    basic, _ = op.weight_only(model, k)
    F, mu, scale, activation, pool = op.parts(model, kind)
    W = op.matrix(model, kind).double().numpy()
    extras = {}
    if kind != "convnext":
        norm = model.layer4[-1].bn2 if kind == "resnet" else model.features[-1][1]
        extras = {
            "mean_in": norm.running_mean.double().numpy(),
            "var_in": norm.running_var.double().numpy(),
            "epsilon": norm.eps,
        }
    maps, details = controls.fit(F, mu, scale, activation, pool, W, **extras)
    for a in ("linear", "analytic"):
        for v, w in zip(basic[a], maps[a], strict=True):
            np.testing.assert_array_equal(v, w)
    meta = op.verify(model, k, op.tensors(maps, "cpu"), torch.randn((2, 3, 224, 224)))
    print(
        "verified",
        k,
        details["robust_status"],
        max(x["max_error"] for x in meta.values()),
        flush=True,
    )


if __name__ == "__main__":
    torch.set_num_threads(2)
    torch.manual_seed(71)
    for name in launch.NETS:
        check(name)
        gc.collect()
