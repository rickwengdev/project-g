"""Diagnose held-out prediction transfer and time full mixers, batch 1, CPU."""

import json
import platform
import time

import numpy as np
import torch
from torch.nn import functional as F

from .data import CACHE, ROOT
from .fused import FusedMixer
from .operator import CrossValidatedMixer, fit_gate, predictions
from .train import SEEDS, TASKS, Backbone


def diagnostic(task):
    with np.load(CACHE / f"input_{task}.npz") as f:
        x = torch.tensor(f["test"])
        labels = torch.tensor(f["labels"])
        y = torch.tensor(f["y"])
        outputs = 1 if task == "age" else int(f["y"].max() + 1)
    model = Backbone(x.shape[1:-1], x.shape[-1], outputs, "cross")
    model.load_state_dict(
        torch.load(CACHE / f"{task}_{SEEDS[0]}_cross.pt", map_location="cpu", weights_only=True)
    )
    model.eval()
    layer = model.mixer
    fused = FusedMixer(layer)
    g, h = len(layer.adj), layer.heads
    counts = {
        "entries": 0,
        "abstained": 0,
        "worse": 0,
        "certified": 0,
        "violations": 0,
        "invalid_bound": 0,
    }
    diffs = []
    swaps = []
    alternatives = {name: [] for name in ["cross", "roll", "equal", "zero"]}

    def score(hidden, shifted):
        y = hidden + shifted
        y = y + model.ff(y)
        pool = (
            F.adaptive_avg_pool2d(y.movedim(-1, 1), 2)
            if y.ndim == 4
            else F.adaptive_avg_pool1d(y.movedim(-1, 1), 4)
        )
        return model.readout(torch.cat([pool.flatten(1), y.flatten(1, -2).amax(1)], 1))

    for frame in x.split(64):
        hidden = model.stem(frame.movedim(-1, 1)).movedim(1, -1)
        z = model.norm(hidden)
        diffs.append((fused(z) - layer(z)).abs().max().item())
        packed = (
            layer.kv(z)
            .flatten(1, -2)
            .index_select(1, layer.order)
            .reshape(len(frame), g, 2, -1, h, 9)
            .double()
        )
        k = packed[..., :1].tanh()
        v = packed[..., 1:]
        valid = torch.ones(k.shape[:4], dtype=torch.bool)
        l, r, v = predictions(k, v, layer.adj, valid, 0.1)
        w = fit_gate(l, r, v).flip(2)

        # The two folds have equal cardinality and no padding in these tasks.
        def dot(a, b):
            return (a * b).mean((3, 5))

        b = torch.stack([dot(l, v), dot(r, v)], -1)
        a = torch.stack([dot(l, l), dot(l, r), dot(l, r), dot(r, r)], -1).unflatten(-1, (2, 2))

        def gain(a, b, w=w):
            return 2 * (b * w).sum(-1) - (w * (a @ w.unsqueeze(-1)).squeeze(-1)).sum(-1)

        target = gain(a, b)
        witness = gain(a.flip(2), b.flip(2))
        for name, gate in [
            ("cross", w),
            ("roll", w.roll(1, dims=1)),
            ("equal", torch.full_like(w, 0.5)),
            ("zero", torch.zeros_like(w)),
        ]:
            u = gate[..., 0].unsqueeze(3).unsqueeze(-1) * l + gate[..., 1].unsqueeze(3).unsqueeze(-1) * r
            unpack = u.reshape(len(frame), -1, z.shape[-1]).index_select(1, layer.inverse).reshape_as(z)
            alternatives[name].append(score(hidden, layer.out(unpack.float())))
        budget = w.sum(-1)
        lower = (
            witness
            - 2 * budget * (b - b.flip(2)).abs().amax(-1)
            - budget.square() * (a - a.flip(2)).abs().amax((-2, -1))
        )
        counts["entries"] += target.numel()
        counts["abstained"] += int((budget == 0).sum())
        counts["worse"] += int((target < -1e-10).sum())
        counts["certified"] += int((lower > 1e-10).sum())
        counts["violations"] += int((witness < -1e-10).sum())
        counts["invalid_bound"] += int((target + 1e-10 < lower).sum())
        swaps.append((w - w.flip(2)).abs().mean().item())
    if counts["invalid_bound"] or counts["violations"] or max(diffs) > 5e-4:
        raise AssertionError((counts, max(diffs)))
    counts["interventions"] = {}
    for name, tensors in alternatives.items():
        result = torch.cat(tensors, 0)
        errors = (
            (result[:, 0] * y.std() + y.mean() - labels).abs()
            if task == "age"
            else (result.argmax(-1) == labels).float()
        )
        counts["interventions"][name] = float(errors.mean())
    counts["max_native_error"] = max(diffs)
    counts["mean_batch_gate_difference"] = float(np.mean(swaps))
    return counts


def bench(shape):
    torch.manual_seed(1729)
    C, H = 24, 3
    block = 10 if shape == (500,) else 8 if len(shape) == 1 else 4
    x = torch.randn((1, *shape, C))
    layer = CrossValidatedMixer(C, shape, block, H).eval()
    fused = FusedMixer(layer)
    equal_source = CrossValidatedMixer(C, shape, block, H, mode="equal").eval()
    equal_source.load_state_dict(layer.state_dict())
    equal = FusedMixer(equal_source)
    baseline = Backbone(shape, 1, 1, "attention").eval()
    conv = Backbone(shape, 1, 1, "conv").eval().local

    def projected(linear):
        q, k, v = baseline.qkv(x).view(1, -1, 3, H, C // H).permute(2, 0, 3, 1, 4)
        if linear:
            q, k = F.elu(q) + 1, F.elu(k) + 1
            y = (q @ (k.transpose(-1, -2) @ v)) / (q @ k.sum(2).unsqueeze(-1)).clamp_min(1e-6)
        else:
            y = F.scaled_dot_product_attention(q, k, v)
        return baseline.proj(y.transpose(1, 2).reshape_as(x))

    def native_core():
        return fused.compute(key, val, mask)

    mask = torch.ones(x.shape[:-1], dtype=torch.bool)
    proj = layer.kv(x).view(1, -1, H, C // H + 1)
    key = proj[..., 0].tanh().contiguous()
    val = proj[..., 1:].contiguous()
    calls = {
        "torch_reference": lambda: layer(x),
        "fused": lambda: fused(x),
        "fused_equal": lambda: equal(x),
        "softmax_sdpa": lambda: projected(False),
        "linear_attention": lambda: projected(True),
        "conv": lambda: conv(x.movedim(-1, 1)).movedim(1, -1),
        "native_core_only": native_core,
    }
    stats = {name: [] for name in calls}
    rng = np.random.default_rng(1729)
    max_diff = float((layer(x) - fused(x)).abs().max())
    if max_diff > 5e-4:
        raise AssertionError(max_diff)
    for _ in range(6):
        for fn in calls.values():
            fn()
    for _ in range(41):
        for name in rng.permutation(list(calls)):
            fn = calls[name]
            t = time.perf_counter_ns()
            fn()
            stats[name].append((time.perf_counter_ns() - t) / 1000)
    d = C // H
    return {
        "shape": list(shape),
        "channels": C,
        "heads": H,
        "block_side": block,
        "max_error": max_diff,
        "cpp_scratch_bytes": 8 * ((2 * len(layer.adj) + 3) * (4 + 2 * d) + 6 * d),
        "time_us": {
            k: {"median": float(np.median(a)), "p95": float(np.percentile(a, 95))}
            for k, a in stats.items()
        },
    }


def whole_model():
    with np.load(CACHE / "input_ford.npz") as f:
        data = torch.as_tensor(f["test"])
    models = {}
    for kind in ("conv", "attention", "none", "cross", "equal", "self"):
        m = Backbone((500,), 1, 2, kind).eval()
        m.load_state_dict(
            torch.load(CACHE / f"ford_{SEEDS[0]}_{kind}.pt", map_location="cpu", weights_only=True)
        )
        models[kind] = m
    changes = {}
    for kind in ("cross", "equal", "self"):
        reference = models[kind]
        expected = torch.cat([reference(frame) for frame in data.split(32)])
        reference.mixer = FusedMixer(reference.mixer)
        actual = torch.cat([reference(frame) for frame in data.split(32)])
        torch.testing.assert_close(actual, expected, rtol=5e-4, atol=1e-4)
        changes[kind] = {
            "max_diff": float((expected - actual).abs().max()),
            "changed": int((expected.argmax(-1) != actual.argmax(-1)).sum()),
        }
    stats = {name: [] for name in models}
    rng = np.random.default_rng(1729)
    for i, index in enumerate(rng.choice(len(data), 138, replace=False)):
        frame = data[index : index + 1]
        for name in rng.permutation(list(models)):
            model = models[name]
            t = time.perf_counter_ns()
            model(frame)
            if i >= 10:
                stats[name].append((time.perf_counter_ns() - t) / 1000)
    return {
        "frames": 128,
        "comparisons": changes,
        "time_us": {
            k: {"median": float(np.median(a)), "p95": float(np.percentile(a, 95))}
            for k, a in stats.items()
        },
    }


def run():
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    result = {
        "torch": str(torch.__version__),
        "platform": platform.machine(),
        "threads": 1,
        "seed": SEEDS[0],
    }
    with torch.inference_mode():
        result["transfer"] = {n: diagnostic(n) for n in (*TASKS, "ford")}
        print(result["transfer"], flush=True)
        result["ford_end_to_end"] = whole_model()
        result["bench"] = []
        for shape in ((32,), (8, 8), (256,), (500,), (1024,), (4096,), (64, 64)):
            r = bench(shape)
            print(shape, {k: round(a["median"], 1) for k, a in r["time_us"].items()}, flush=True)
            result["bench"].append(r)
    (ROOT / "reports/cvrm_diagnostics.json").write_text(json.dumps(result, indent=2) + "\n")


if __name__ == "__main__":
    run()
