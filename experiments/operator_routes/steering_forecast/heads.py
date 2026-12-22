"""Descriptive: how well three per-head constants explain the measured head response at the steered block."""

import json
import sys

import numpy as np
import torch

from experiments.operator_routes.common import gpt2

from . import forecast as fc
from . import freeze

DOSES = (0.05, 0.6)


@torch.inference_mode()
def measured(block, x, pushes):
    """Mean change of every head output before the output matrix: pushes x heads x 64."""
    base = fc.attention(block, x)[1]
    return torch.stack([(fc.attention(block, x + d)[1] - base)[:, :, 1:].mean((0, 2)) for d in pushes.to(x)]).cpu().double()


def explain(net, device_net, phase, layer):
    data = np.load(fc.CACHE / f"{phase}_{layer}.npz")
    stats = fc.pool({k[11:]: torch.tensor(data[k]) for k in data.files if k.startswith("population/")})
    push = torch.tensor(data["push"])
    x = fc.entry(device_net, fc.tokens(f"{phase}_test").to("mps"), layer)
    w = net.h[layer]
    value = w.attn_c_attn_w[:, 2 * fc.WIDTH :].double()
    bias = (w.attn_c_attn_b[2 * fc.WIDTH :].double() + w.ln_1.bias.double() @ value).view(fc.HEADS, -1)
    kappa, open_share = stats["kappa"][layer], (1 - stats["sink"][layer]) * stats["inverse_1"][layer]
    out = dict(kappa=kappa.tolist(), one_minus_sink=(1 - stats["sink"][layer]).tolist(), doses={})
    for dose in DOSES:
        c = fc.center(dose * push.double())
        ratio = fc.Forecast.ratio(stats["scale_1"][layer], stats["entry"][layer], c)[:, None, None]
        unit = ((c * w.ln_1.weight.double()) @ value).view(len(c), fc.HEADS, -1) / ratio
        change = measured(device_net.h[layer], x, dose * push)
        rest = change - (1 / ratio - 1) * (stats["head"][layer] - bias)
        free = (rest * unit).sum((0, 2)) / unit.square().sum((0, 2))
        flat = lambda shape: shape * ((rest * unit).sum((0, 2)) @ shape) / (unit.square().sum((0, 2)) @ shape.square())
        rules = {"kappa": kappa, "one constant, best scale": flat(torch.ones(fc.HEADS).double()),
                 "1 - attention to position 0, mean 1/rms": open_share,
                 "1 - attention to position 0, best scale": flat(open_share), "free per head": free}
        lost = {n: (rest - v[:, None] * unit).square().sum((0, 2)) for n, v in rules.items()}
        power = change.square().sum((0, 2))
        out["doses"][str(dose)] = dict(
            fitted_coefficient=free.tolist(),
            explained_layer={n: float(1 - v.sum() / power.sum()) for n, v in lost.items()},
            explained_head={n: (1 - v / power).tolist() for n, v in lost.items()},
            correlation_with_fitted={"kappa": float(np.corrcoef(kappa, free)[0, 1]),
                                     "1 - attention to position 0": float(np.corrcoef(open_share, free)[0, 1])})
    return out


def main(phase, layers):
    if phase == "confirm":
        freeze.require()
    net, device_net = gpt2.load(), gpt2.load().to("mps")
    result = {str(layer): explain(net, device_net, phase, layer) for layer in layers}
    (fc.REPORT / f"{phase}_heads.json").write_text(json.dumps(result, indent=1))
    for layer, r in result.items():
        for dose, v in r["doses"].items():
            print(layer, dose, v["explained_layer"], v["correlation_with_fitted"])


if __name__ == "__main__":
    main(sys.argv[1], [int(x) for x in sys.argv[2:]])
