"""Exploratory, added after the Gate A confirmation was seen: an exact split of the forecast error.

The true mean shift is the push plus the sum over blocks of the mean change of the attention output and of
the MLP output. The forecast is the same sum with its own terms. So
    truth - forecast = sum_i (attention_true_i - attention_forecast_i) + sum_i (mlp_true_i - mlp_forecast_i)
holds exactly, and the squared error splits into an attention part, an MLP part and twice their inner product.

python -B -m experiments.mech_estimate.budget confirm
"""

import json
import sys

import numpy as np
import torch

from experiments.operator_routes.common import gpt2
from experiments.operator_routes.steering_forecast import forecast as fc

from . import data
from .ledger import PER_KIND, Ledger, step

torch.set_num_threads(4)


@torch.inference_mode()
def split(book, push):
    s, d = book.stats, push.double().clone()
    x = book.entry + push.float()
    attention, mlp = torch.zeros(fc.WIDTH, dtype=torch.double), torch.zeros(fc.WIDTH, dtype=torch.double)
    for offset, block in enumerate(book.net.h[book.layer :]):
        i, plain, w = book.layer + offset, book.plain[offset], book.weights[book.layer + offset]
        hot = step(block, x)
        true_attention = ((hot["mid"] - hot["x"]) - (plain["mid"] - plain["x"]))[:, 1:].mean(1).double().mean(0)
        true_mlp = ((hot["out"] - hot["mid"]) - (plain["out"] - plain["mid"]))[:, 1:].mean(1).double().mean(0)
        value, out = w["attn_c_attn_w"][:, 2 * fc.WIDTH :], w["attn_c_proj_w"]
        fixed = (w["attn_c_attn_b"][2 * fc.WIDTH :] + w["ln_1.bias"] @ value) @ out + w["attn_c_proj_b"]
        c = fc.center(d)
        r = fc.Forecast.ratio(s["scale_1"][i], s["entry"][i], c)
        z = ((c * w["ln_1.weight"]) @ value).view(fc.HEADS, -1) * s["kappa"][i][:, None]
        guess = z.flatten() @ out / r + (1 / r - 1) * (s["attention"][i] - fixed)
        attention += true_attention - guess
        d = d + guess
        c = fc.center(d)
        r = fc.Forecast.ratio(s["scale_2"][i], s["middle"][i], c)
        bias = w["mlp_c_fc_b"] + w["ln_2.bias"] @ w["mlp_c_fc_w"]
        mean = bias + (s["pre"][i] - bias) / r + (c * w["ln_2.weight"]) @ w["mlp_c_fc_w"] / s["scale_2"][i] / r
        guess = (fc.Forecast.expected(mean, s["sd"][i] / r) - fc.Forecast.expected(s["pre"][i], s["sd"][i])) @ w["mlp_c_proj_w"]
        mlp += true_mlp - guess
        d = d + guess
        x = hot["out"]
    truth = (x - book.final)[:, 1:].mean(1).double().mean(0)
    a, m, total = fc.center(attention), fc.center(mlp), fc.center(truth - d)
    assert torch.allclose(a + m, total, atol=1e-3 * float(total.norm()) + 1e-6), "the split does not add up"
    e = float(total.square().sum())
    return float(a.square().sum()) / e, float(m.square().sum()) / e, float(2 * a @ m) / e


def main(phase):
    net = gpt2.load()
    out = {}
    for layer in data.LAYERS:
        directions, unit = data.pushes(net, phase, layer)
        book = Ledger(net, data.tokens(f"{phase}_test"), layer)
        rows = np.array([split(book, directions[j] * unit * data.MAIN) for j in data.subset(PER_KIND[phase])])
        out[str(layer)] = dict(vectors=len(rows), attention_share=rows[:, 0].mean(), mlp_share=rows[:, 1].mean(), cross_share=rows[:, 2].mean(),
                               median=np.median(rows, 0).tolist(), share_of_vectors_with_cancelling_parts=float((rows[:, 2] < 0).mean()))
        print("layer", layer, {k: (round(float(v), 3) if not isinstance(v, list) else [round(x, 3) for x in v]) for k, v in out[str(layer)].items()}, flush=True)
    (data.REPORT / f"budget_{phase}.json").write_text(json.dumps({k: {a: (float(b) if not isinstance(b, list) else b) for a, b in v.items()} for k, v in out.items()}, indent=1) + "\n")


if __name__ == "__main__":
    main(sys.argv[1])
