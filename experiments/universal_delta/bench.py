"""Independent real-network interventions for the universal operator experiments."""

from __future__ import annotations

import argparse
import gc
import math
import time
from copy import deepcopy

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from experiments.cvrm.train import Backbone

from . import compress
from .common import BASE, DATA, HERE, OUT, digest, read, save

TRIALS = DATA / "bench"
PLAN = HERE / "plan.json"
PANEL = read(PLAN)
EXTRA = ("digits", "speech", "activity", "ford", "age")
CACHE = BASE / "data/phase2"
UCR = tuple(sorted(p.stem for p in CACHE.glob("*.npz")))
NETWORKS = ("conv", "attention")
LAYERS = ("mixer", "ff")
MODES = ("clean", "affine", "noise")
LOCK = OUT / "bench_lock.json"
torch.set_num_threads(1)


def file(key):
    return (
        BASE / "data/cross" / ("input_" + key + ".npz")
        if key in EXTRA
        else CACHE / (key + ".npz")
    )


def sources():
    return {
        p.name: digest(p)
        for p in (
            PLAN,
            HERE / "bench.py",
            HERE / "compress.py",
            HERE / "solver.py",
            BASE / "experiments/cvrm/train.py",
            BASE / "experiments/cvrm/operator.py",
        )
    }


def seal():
    if len(UCR) != 35 or set(UCR) & set(EXTRA):
        raise ValueError("Task drift")
    save(
        LOCK,
        {
            "plan": sources(),
            "ucr": UCR,
            "other": EXTRA,
            "networks": NETWORKS,
            "interventions": LAYERS,
            "conditions": MODES,
            "seeds": PANEL["seeds"],
            "files": {k: digest(file(k)) for k in (*UCR, *EXTRA)},
            "torch": str(torch.__version__),
            "numpy": np.__version__,
        },
        once=True,
    )


def arrays(key):
    with np.load(file(key), allow_pickle=False) as z:
        cols = (
            ("train", "y", "test", "labels") if key in EXTRA else ("x", "y", "xt", "yt")
        )
        return [torch.from_numpy(z[c]) for c in cols]


def train(key, seed, kind, x, y):
    torch.manual_seed(seed)
    regression = key == "age"
    net = Backbone(
        x.shape[1:-1], x.shape[-1], 1 if regression else int(y.max() + 1), kind, dim=24
    )
    optim = torch.optim.AdamW(net.parameters(), lr=0.003, weight_decay=0.01)
    epochs = {"digits": 18, "ford": 6}.get(key, 10 if key in EXTRA else 40)
    bs = 32 if key == "ford" else (128 if key in EXTRA else 64)
    rng = torch.Generator().manual_seed(seed)
    if regression:
        y = (y - y.mean()) / y.std()
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(optim, epochs, eta_min=0.0003)
    for _ in range(epochs):
        for idx in torch.randperm(len(x), generator=rng).split(bs):
            optim.zero_grad(set_to_none=True)
            s = net(x[idx])
            loss = (
                F.smooth_l1_loss(s[:, 0], y[idx])
                if regression
                else F.cross_entropy(s, y[idx])
            )
            loss.backward()
            optim.step()
        schedule.step()
    return net.eval()


def scenarios(x, seed):
    noise = torch.randn(x.shape, generator=torch.Generator().manual_seed(seed)) * 0.15
    return x, x * 0.8 + 0.15, x + noise


class ThinAttention(nn.Module):
    """Remove one complete Q/K/V head and the corresponding projection inputs."""

    def __init__(self, base, keep):
        super().__init__()
        hidden = base.qkv.in_features
        width = hidden // base.heads
        count = len(keep)
        self.heads = count // width
        self.width = width
        self.qkv = nn.Linear(hidden, count * 3, bias=False)
        self.proj = nn.Linear(count, hidden, bias=False)
        rows = np.concatenate([keep, keep + hidden, keep + 2 * hidden])
        self.qkv.weight.copy_(base.qkv.weight[rows])
        self.proj.weight.copy_(base.proj.weight[:, keep])

    def forward(self, x):
        q, k, v = (
            self.qkv(x)
            .reshape(len(x), -1, 3, self.heads, self.width)
            .permute(2, 0, 3, 1, 4)
        )
        h = F.scaled_dot_product_attention(q, k, v)
        return self.proj(h.transpose(1, 2).reshape(*x.shape[:-1], -1))


class ThinLocal(nn.Module):
    """Slice channels before the depthwise conv. The residual width stays fixed."""

    def __init__(self, base, keep):
        super().__init__()
        self.register_buffer("keep", torch.as_tensor(keep))
        k = len(keep)
        layers = base.local
        T = type(layers[0])
        self.depthwise = T(k, k, 3, padding=1, groups=k, bias=False)
        self.project = T(k, layers[1].out_channels, 1, bias=False)
        self.depthwise.weight.copy_(layers[0].weight[keep])
        self.project.weight.copy_(layers[1].weight[:, keep])

    def forward(self, x):
        return self.project(self.depthwise(x.index_select(1, self.keep)))


def projection(net, layer):
    if layer == "ff":
        return net.ff[3]
    if net.kind == "attention":
        return net.proj
    if net.kind == "conv":
        return net.local.project if isinstance(net.local, ThinLocal) else net.local[1]
    return net.mixer.proj


def matrix(m):
    return (
        m.weight.detach()
        .cpu()
        .numpy()
        .reshape(m.weight.shape[0], m.weight.shape[1])
        .T.copy()
    )


@torch.no_grad()
def narrow(base, layer, keep):
    net = deepcopy(base)
    if layer == "ff":
        a, b = base.ff[1], base.ff[3]
        net.ff[1] = nn.Linear(a.in_features, len(keep))
        net.ff[1].weight.copy_(a.weight[keep])
        net.ff[1].bias.copy_(a.bias[keep])
        net.ff[3] = nn.Linear(len(keep), b.out_features)
        net.ff[3].weight.copy_(b.weight[:, keep])
        net.ff[3].bias.copy_(b.bias)
    elif base.kind == "attention":
        net.mixer = ThinAttention(base, keep)
        del net.proj, net.qkv
        net.kind = "thin_attention"
    elif base.kind == "conv":
        net.local = ThinLocal(base, keep)
    else:
        raise ValueError("Unexpected backbone")
    np.testing.assert_array_equal(
        matrix(projection(net, layer)), matrix(projection(base, layer))[keep]
    )
    return net.eval()


def activations(net, layer, x):
    m = projection(net, layer)
    batches = []

    def tap(mod, args):
        v = args[0].detach()
        if not isinstance(mod, nn.Linear):
            v = v.movedim(1, -1)
        batches.append(v.reshape(-1, v.shape[-1]).contiguous())

    hook = m.register_forward_pre_hook(tap)
    try:
        output = torch.cat([net(b) for b in x.split(64)])
    finally:
        hook.remove()
    return torch.cat(batches).numpy(), output


def put(net, layer, w):
    a = projection(net, layer)
    a.weight.copy_(torch.as_tensor(w.T.copy()).reshape_as(a.weight))


def parameter_count(net):
    return sum(p.numel() for p in net.parameters())


def mac(net, side):
    # Multiplications from Conv, QK^T, AV, affine maps. No assumption that
    # computation saved implies a latency reduction after gathering channels.
    length = math.prod(side)
    total = 0
    for name, m in net.named_modules():
        if isinstance(m, (nn.Conv1d, nn.Conv2d, nn.Linear)):
            total += m.weight.numel() * (1 if name.startswith("readout.") else length)
    if net.kind.endswith("attention"):
        width = (
            net.qkv.out_features // 3
            if net.kind == "attention"
            else net.mixer.qkv.out_features // 3
        )
        total += 2 * width * length * length
    return total


def metric(s, labels, y):
    if not torch.isfinite(s).all():
        raise FloatingPointError("Invalid prediction")
    if y.is_floating_point():
        return float((s[:, 0] * y.std() + y.mean() - labels).abs().mean())
    return float((s.argmax(1) == labels).double().mean() * 100.0)


@torch.inference_mode()
def evaluate(net, layer, x, y, xt, yt, seed):
    chosen = torch.randperm(
        len(x), generator=torch.Generator().manual_seed(seed + 313)
    )[:128]
    xs = scenarios(x[chosen], seed + 381)
    inputs = [activations(net, layer, v)[0] for v in xs]
    w = matrix(projection(net, layer))
    keep = 24 if layer == "ff" else 16
    block = 8 if net.kind == "attention" and layer == "mixer" else 1
    idx, weights, fit = compress.build(inputs, w, keep, block=block)
    narrow_net = narrow(net, layer, idx)
    n0, n1 = parameter_count(net), parameter_count(narrow_net)
    mac0, mac1 = mac(net, x.shape[1:-1]), mac(narrow_net, x.shape[1:-1])
    assert n1 < n0 and mac1 < mac0
    effect = {}
    max_error = 0.0
    for case, z in zip(MODES, scenarios(xt, seed + 909), strict=True):
        features, initial = activations(net, layer, z)
        # No test statistics participate in a correction.
        loss = compress.measurement(features, w, idx, weights)
        scores = {"original": metric(initial, yt, y)}
        drift = {}
        for a, mat in weights.items():
            put(narrow_net, layer, mat)
            if a == "naive":
                slim, output = activations(narrow_net, layer, z)
                max_error = max(max_error, float(np.max(abs(slim - features[:, idx]))))
                np.testing.assert_allclose(slim, features[:, idx], atol=3e-5, rtol=2e-5)
            else:
                output = torch.cat([narrow_net(b) for b in z.split(64)])
            scores[a] = metric(output, yt, y)
            drift[a] = float(((output - initial) ** 2).mean())
        effect[case] = {"layer_error_ratio": loss, "network_mse": drift, "task": scores}
    return {
        "layer": layer,
        "kept": keep,
        "calibration": len(chosen),
        "params": [n0, n1],
        "mac": [mac0, mac1],
        "input_error_after_pruning": max_error,
        "fit": fit,
        "evaluation": effect,
    }


def result_file(k, kind, seed):
    return TRIALS / f"{k}_{kind}_{seed}.json"


def trial(k, kind, seed, state):
    f = result_file(k, kind, seed)
    pin = digest(LOCK)
    if f.exists():
        if read(f)["lock"] != pin:
            raise ValueError("Old result")
        return
    if digest(file(k)) != state["files"][k]:
        raise ValueError("Source changed")
    tick = time.perf_counter()
    x, y, xt, yt = arrays(k)
    net = train(k, seed, kind, x, y)
    result = {a: evaluate(net, a, x, y, xt, yt, seed) for a in LAYERS}
    save(
        f,
        {
            "lock": pin,
            "name": k,
            "backbone": kind,
            "seed": seed,
            "test": len(yt),
            "metric": "mae_years" if k == "age" else "accuracy_pct",
            "layers": result,
        },
        once=True,
    )
    print(k, kind, seed, round(time.perf_counter() - tick, 2), flush=True)
    gc.collect()


def run(mode, index, count):
    check = read(LOCK)
    if sources() != check["plan"]:
        raise ValueError("Benchmark code changed")
    keys = {"ucr": list(UCR), "extra": list(EXTRA), "all": [*UCR, *EXTRA]}[mode]
    cases = [(k, b, s) for k in keys for b in NETWORKS for s in check["seeds"]]
    for i, (k, b, s) in enumerate(cases):
        if i % count == index:
            trial(k, b, s, check)


def smoke():
    torch.manual_seed(6)
    for k in ("digits", "Coffee"):
        x, y, xt, yt = arrays(k)
        for mode in NETWORKS:
            model = Backbone(
                x.shape[1:-1], x.shape[-1], int(y.max()) + 1, mode, dim=24
            ).eval()
            for layer in LAYERS:
                r = evaluate(model, layer, x[:14], y[:14], xt[:8], yt[:8], 21)
                print(
                    k,
                    mode,
                    layer,
                    r["input_error_after_pruning"],
                    r["fit"]["joint"]["status"],
                    flush=True,
                )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("action", choices=("seal", "smoke", "ucr", "extra", "all"))
    p.add_argument("index", type=int, nargs="?", default=0)
    p.add_argument("count", type=int, nargs="?", default=1)
    args = p.parse_args()
    if args.action == "seal":
        seal()
    elif args.action == "smoke":
        smoke()
    else:
        if not 0 <= args.index < args.count:
            raise ValueError("Bad shard")
        run(args.action, args.index, args.count)
