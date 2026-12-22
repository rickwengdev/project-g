"""Gate A: where the error of the closed-form forecast comes from.

The forecast rests on four approximations. Each can be replaced by the value
measured in the steered run itself:
  O1  attention patterns stay as they were      -> head gains and pattern change from the steered patterns
  O2  LayerNorm scale follows from the mean push -> measured scale ratios
  O3  mean and sd of every MLP unit as forecast  -> measured mean and sd, still Gaussian
  O4  every MLP unit is Gaussian                 -> measured shape, forecast mean and sd
O3 and O4 together are the measured mean activation. "all" is O1 to O4.
Unsteered statistics come from the same test sequences as the truth, so that
what is left with every oracle on is the form of the forecast itself.

python -B -m experiments.mech_estimate.ledger dev|confirm LAYER...
"""

import json
import sys
import time

import numpy as np
import torch

from experiments.operator_routes.common import gpt2
from experiments.operator_routes.steering_forecast import forecast as fc

from . import data

torch.set_num_threads(4)
CONFIGS = {"base": "", "O1": "1", "O2": "2", "O3": "3", "O4": "4", "O12": "12", "O13": "13", "O34": "34", "all": "1234"}
PER_KIND = {"dev": 3, "confirm": 12}
MASK = torch.ones(fc.LENGTH, fc.LENGTH, dtype=torch.bool).tril()


def heads(block, x):
    """Attention pattern and per-head value vectors."""
    b, n, _ = x.shape
    q, k, v = (block.ln_1(x) @ block.attn_c_attn_w + block.attn_c_attn_b).split(fc.WIDTH, 2)
    q, k, v = (t.view(b, n, fc.HEADS, -1).transpose(1, 2) for t in (q, k, v))
    return (q @ k.transpose(-1, -2) / 8).masked_fill(~MASK, -torch.inf).softmax(-1), v


def step(block, x):
    """One block, keeping what the oracles need."""
    pattern, value = heads(block, x)
    mixed = (pattern @ value).transpose(1, 2).flatten(2) @ block.attn_c_proj_w + block.attn_c_proj_b
    mid = x + mixed
    pre = block.ln_2(mid) @ block.mlp_c_fc_w + block.mlp_c_fc_b
    return dict(pattern=pattern, value=value, mid=mid, pre=pre, x=x,
                out=mid + fc.gelu(pre) @ block.mlp_c_proj_w + block.mlp_c_proj_b)


def harmonic(x):
    """Pooled LayerNorm scale as the forecast defines it: inverse of the mean inverse rms, positions >= 1."""
    return 1 / (1 / fc.rms(x))[:, 1:].mean(1).mean().double()


def moments(pre):
    a = pre[:, 1:].double()
    mean, square = a.mean(1).mean(0), a.square().mean(1).mean(0)
    n = a.shape[0] * a.shape[1]
    return mean, ((square - mean.square()) * n / (n - 1)).clamp_min(0).sqrt()


class Ledger:
    def __init__(self, net, ids, layer):
        self.net, self.layer = net, layer
        self.entry = fc.entry(net, ids, layer)
        self.stats = fc.pool(fc.sequence_statistics(net, ids))
        self.weights = fc.Forecast(net).blocks
        self.plain = []
        x = self.entry
        with torch.inference_mode():
            for block in net.h[layer:]:
                s = step(block, x)
                s["inverse"] = 1 / fc.rms(x)
                s["active"] = fc.gelu(s["pre"][:, 1:]).double().mean((0, 1))
                self.plain.append(s)
                x = s["out"]
        self.final = x

    @torch.inference_mode()
    def run(self, push):
        """Squared error of every configuration for one push, plus the truth's squared norm."""
        d = {name: push.double().clone() for name in CONFIGS}
        x = self.entry + push.float()
        for offset, block in enumerate(self.net.h[self.layer :]):
            i, plain, w, s = self.layer + offset, self.plain[offset], self.weights[self.layer + offset], self.stats
            hot = step(block, x)
            kappa = (hot["pattern"][:, :, 1:] * plain["inverse"][:, None, None]).sum(-1).mean((0, 2)).double()
            moved = ((hot["pattern"] - plain["pattern"]) @ plain["value"])[:, :, 1:].mean((0, 2)).double()
            ratio_1 = harmonic(x) / s["scale_1"][i]
            ratio_2 = harmonic(hot["mid"]) / s["scale_2"][i]
            mean, sd = moments(hot["pre"])
            shape = ((hot["pre"][:, 1:].double() - mean) / sd.clamp_min(1e-9)).flatten(0, 1)
            active = fc.gelu(hot["pre"][:, 1:]).double().mean((0, 1))
            value, out = w["attn_c_attn_w"][:, 2 * fc.WIDTH :], w["attn_c_proj_w"]
            fixed = (w["attn_c_attn_b"][2 * fc.WIDTH :] + w["ln_1.bias"] @ value) @ out + w["attn_c_proj_b"]
            bias = w["mlp_c_fc_b"] + w["ln_2.bias"] @ w["mlp_c_fc_w"]
            for name, on in CONFIGS.items():
                c = fc.center(d[name])
                r = ratio_1 if "2" in on else fc.Forecast.ratio(s["scale_1"][i], s["entry"][i], c)
                z = ((c * w["ln_1.weight"]) @ value).view(fc.HEADS, -1) * (kappa if "1" in on else s["kappa"][i])[:, None]
                if "1" in on:
                    z = z + moved
                d[name] = d[name] + z.flatten() @ out / r + (1 / r - 1) * (s["attention"][i] - fixed)
                c = fc.center(d[name])
                r = ratio_2 if "2" in on else fc.Forecast.ratio(s["scale_2"][i], s["middle"][i], c)
                guess = bias + (s["pre"][i] - bias) / r + (c * w["ln_2.weight"]) @ w["mlp_c_fc_w"] / s["scale_2"][i] / r
                spread = s["sd"][i] / r
                if "3" in on and "4" in on:
                    new, old = active, plain["active"]
                elif "3" in on:
                    new, old = fc.Forecast.expected(mean, sd), fc.Forecast.expected(s["pre"][i], s["sd"][i])
                elif "4" in on:
                    new, old = fc.gelu(guess + spread * shape).mean(0), plain["active"]
                else:
                    new, old = fc.Forecast.expected(guess, spread), fc.Forecast.expected(s["pre"][i], s["sd"][i])
                d[name] = d[name] + (new - old) @ w["mlp_c_proj_w"]
            x = hot["out"]
        truth = fc.center((x - self.final)[:, 1:].mean(1).double().mean(0))
        return {name: float((fc.center(v) - truth).square().sum()) for name, v in d.items()}, float(truth.square().sum()), d["base"]


def measure(phase, layer):
    target = data.CACHE / f"ledger_{phase}_{layer}.json"
    if target.exists():
        return
    clock = time.time()
    net = gpt2.load()
    directions, unit = data.pushes(net, phase, layer)
    book = Ledger(net, data.tokens(f"{phase}_test"), layer)
    population = fc.pool(fc.sequence_statistics(net, data.tokens(f"{phase}_population")))
    reference = fc.Forecast(net)
    rows = []
    for j in data.subset(PER_KIND[phase]):
        push = directions[j] * unit * data.MAIN
        errors, size, base = book.run(push)
        same = reference(book.stats, push[None], layer)[0]
        assert torch.allclose(same, base, rtol=1e-9, atol=1e-9), "base differs from the published forecast"
        truth_gap = float((fc.center(reference(population, push[None], layer)[0]) - fc.center(base)).square().sum())
        rows.append(dict(index=j, kind=data.kind_of(j), truth=size, population_minus_test_forecast=truth_gap, **errors))
        print(phase, layer, j, round(time.time() - clock, 1), {k: round(v / errors["base"], 3) for k, v in errors.items()}, flush=True)
    data.CACHE.mkdir(parents=True, exist_ok=True)
    target.write_text(json.dumps(dict(layer=layer, phase=phase, unit=unit, dose=data.MAIN, seconds=time.time() - clock, rows=rows)) + "\n")


if __name__ == "__main__":
    for number in sys.argv[2:]:
        measure(sys.argv[1], int(number))
