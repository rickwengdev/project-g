"""Synchronous warm start measurements. No allocation or transfer of inputs in timed regions."""

import argparse
import copy
import json
import platform
from time import perf_counter_ns

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from experiments.cvrm.fused import FusedMixer

from .data import CACHE, OUT
from .metal import MetalMixer
from .model import classifier
from .packed import Packed


def sync(device):
    if device == "mps":
        torch.mps.synchronize()
    elif device == "cuda":
        torch.cuda.synchronize()


def measure(variants, device, inputs, warm=8):
    rng = np.random.default_rng(812)
    trace = {m: [] for m in variants}
    for i in range(-warm, len(inputs)):
        frame = inputs[i]
        for key in rng.permutation(list(variants)):
            call = variants[key]
            sync(device)
            start = perf_counter_ns()
            result = call(frame)
            sync(device)
            elapsed = (perf_counter_ns() - start) / 1000
            if i >= 0:
                trace[key].append(elapsed)
            del result
    return {
        key: {"median_us": float(np.median(ts)), "p95_us": float(np.percentile(ts, 95))}
        for key, ts in trace.items()
    }


class Controls(nn.Module):
    def __init__(self, n, channels, mode):
        super().__init__()
        self.mode = mode
        self.net = classifier((n,), 1, 2, mode, channels)
        if mode == "anchored":
            self.net.mixer.raw.copy_(torch.tensor([-0.2, 0.1, 0.25]))

    def forward(self, x):
        if self.mode == "conv":
            return self.net.local(x.transpose(1, 2)).transpose(1, 2)
        if self.mode == "attention":
            q, k, v = self.net.qkv(x).reshape(len(x), x.shape[1], 3, 3, -1).permute(2, 0, 3, 1, 4)
            mix = F.scaled_dot_product_attention(q, k, v)
            return self.net.proj(mix.transpose(1, 2).reshape_as(x))
        return self.net.mixer(x)


def optimized(mod, device):
    if device == "cpu":
        return Packed(mod)
    if device == "mps":
        return MetalMixer(mod)
    return mod


def layer_bench(n, width, device, trials):
    inputs = torch.randn(trials, n, width)
    variants = {}
    checks = {}
    for mode in ("equal", "cross", "anchored", "attention", "linear", "conv"):
        block = Controls(n, width, mode).eval()
        compare = mode in ("equal", "cross", "anchored")
        if compare:
            expected = block(inputs[:2])
        impl = copy.deepcopy(block).to(device)
        if compare and device != "cuda":
            variants[mode + "_torch"] = impl
            if device == "cpu" and mode != "anchored":
                variants[mode + "_v1"] = FusedMixer(impl.net.mixer)
            impl = optimized(impl.net.mixer, device)
        if compare:
            actual = impl(inputs[:2].to(device)).cpu()
            checks[mode] = float((actual - expected).abs().max())
            torch.testing.assert_close(actual, expected, atol=1e-4, rtol=1e-3)
        variants[mode] = impl
    return {
        "N": n,
        "C": width,
        "B": 1,
        "max_diff": checks,
        "times": measure(variants, device, [x.unsqueeze(0) for x in inputs.to(device)]),
    }


def end_to_end(task, device):
    with np.load(CACHE / (task + ".npz")) as f:
        inputs = torch.from_numpy(f["xt"])
        y = torch.from_numpy(f["yt"])
    models = {}
    checks = {}
    for mode in ("equal", "anchored", "conv", "linear", "attention"):
        model = classifier(inputs.shape[1:-1], 1, int(y.max() + 1), mode, 24).eval()
        path = CACHE / "trials" / f"{task}_137_{mode}_24.pt"
        model.load_state_dict(torch.load(path, map_location="cpu", weights_only=True))
        ref = model(inputs)
        torch.testing.assert_close(ref.argmax(1), torch.from_numpy(np.load(path.with_suffix(".npy"))))
        model = model.to(device)
        if mode in ("equal", "anchored"):
            if device == "cpu" and mode == "equal":
                older = copy.deepcopy(model)
                older.mixer = FusedMixer(older.mixer)
                models["equal_v1"] = older
            model.mixer = optimized(model.mixer, device)
        pred = model(inputs.to(device)).cpu()
        checks[mode] = {
            "changes": int((ref.argmax(1) != pred.argmax(1)).sum()),
            "max_diff": float((pred - ref).abs().max()),
        }
        torch.testing.assert_close(pred, ref, rtol=2e-3, atol=1e-3)
        models[mode] = model
    sample = inputs[torch.randperm(len(inputs))[:128]].to(device)
    return {"dataset": task, "checks": checks, "times": measure(models, device, list(sample.split(1)))}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--device", choices=("cpu", "mps", "cuda"), required=True)
    parser.add_argument("--quick", action="store_true")
    args = parser.parse_args()
    device = args.device
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    torch.manual_seed(981)
    if device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("No CUDA device")
    if device == "mps" and not torch.backends.mps.is_available():
        raise RuntimeError("No MPS device")
    trials = 10 if args.quick else 41
    result = {
        "device": device,
        "torch": str(torch.__version__),
        "architecture": platform.machine(),
        "threads": 1,
        "warmup": 8,
        "trials": trials,
        "layers": [],
        "models": [],
    }
    if device == "cuda":
        result["accelerator"] = torch.cuda.get_device_name()
        result["implementation"] = "PyTorch reference, no custom CUDA"
    with torch.inference_mode():
        for n, width in [(32, 24), (256, 24), (500, 24), (1024, 12), (1024, 24), (1024, 48), (4096, 24)]:
            data = layer_bench(n, width, device, trials)
            result["layers"].append(data)
            print(n, width, {k: round(a["median_us"], 1) for k, a in data["times"].items()}, flush=True)
        for name in ("GunPoint", "SyntheticControl"):
            row = end_to_end(name, device)
            result["models"].append(row)
            print(name, row, flush=True)
    if not args.quick:
        OUT.mkdir(parents=True, exist_ok=True)
        (OUT / f"{device}_{platform.machine()}.json").write_text(json.dumps(result, indent=2) + "\n")


if __name__ == "__main__":
    main()
