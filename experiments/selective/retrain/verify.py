"""CPU-only, synthetic equivalence, isolation and optimization checks.

This can be run with just a weight-free architecture. The optional source
argument enables a separate, pinned published-weight equivalence control.
No dataset or app imports. All training updates here are diagnostic only.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import platform
import tempfile
from pathlib import Path

import numpy as np
import onnx
import onnxruntime as ort
import torch
from torch import nn
from torch.nn import functional as F

if __package__:
    from . import yv2_schema as schema
    from .diagnostics import dependencies, profile
    from .network import Network, native_outputs
else:
    import yv2_schema as schema
    from diagnostics import dependencies, profile
    from network import Network, native_outputs

SEED = 17420
TOLERANCE = {"raw": 0.001, "pixels": 0.02, "probabilities": 0.00005}
HERE = Path(__file__).resolve().parent


def file_hash(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        while b := f.read(1 << 20):
            h.update(b)
    return h.hexdigest()


def state_hash(net):
    h = hashlib.sha256()
    for k, v in sorted(net.state_dict().items()):
        h.update(k.encode())
        h.update(str((v.dtype, tuple(v.shape))).encode())
        h.update(v.detach().cpu().numpy().tobytes())
    return h.hexdigest()


def reject(fn):
    try:
        fn()
    except ValueError as e:
        return str(e)
    raise AssertionError("Expected a refusal")


def patterns():
    rng = torch.Generator().manual_seed(4051)
    axis = torch.linspace(0, 1, 640)
    y, x = torch.meshgrid(axis, axis, indexing="ij")
    return {
        "uniform_noise": torch.rand(1, 3, 640, 640, generator=rng),
        "ramps_and_grid": torch.stack((x, y, torch.sin(63 * x + y * 35) * 0.5 + 0.5))[
            None
        ],
        "zero": torch.zeros(1, 3, 640, 640),
    }


def measure(a, b):
    err = np.abs(a - b)
    if not np.isfinite(err).all():
        raise ValueError("Nonfinite prediction")
    return {
        "max": float(err.max()),
        "mean": float(err.mean(dtype="d")),
        "p999": float(np.quantile(err, 0.999)),
    }


@torch.no_grad()
def parity(net, path, images):
    opts = ort.SessionOptions()
    opts.intra_op_num_threads = opts.inter_op_num_threads = 1
    rt = ort.InferenceSession(str(path), opts, providers=["CPUExecutionProvider"])
    net.eval()
    result = {}
    for key, image in images.items():
        raw = net(image)
        pred = [v.numpy() for v in native_outputs(raw)]
        target = rt.run(None, {"images": image.numpy()})
        if [p.shape for p in pred] != [t.shape for t in target]:
            raise ValueError("Native output shape mismatch")
        errors = {
            "raw": [measure(p, t) for p, t in zip(pred[1:], target[1:], strict=True)],
            "pixels": measure(pred[0][..., :4], target[0][..., :4]),
            "probabilities": measure(pred[0][..., 4:], target[0][..., 4:]),
        }
        if (
            max(v["max"] for v in errors["raw"]) > TOLERANCE["raw"]
            or errors["pixels"]["max"] > TOLERANCE["pixels"]
            or errors["probabilities"]["max"] > TOLERANCE["probabilities"]
        ):
            raise ValueError((key, errors))
        result[key] = errors
    # Verify that batch two is not silently collapsed by an ONNX reshape from batch one.
    paired = list(images.values())[:2]
    batch = net(torch.cat(paired))
    for i, image in enumerate(paired):
        for actual, ref in zip(batch, net(image), strict=True):
            torch.testing.assert_close(actual[i : i + 1], ref, atol=0.001, rtol=0)
    return result


def baseline(source, work, images):
    if file_hash(source) != schema.SOURCE_SHA256:
        raise ValueError("Not the expected published release")
    net = Network(source)
    copy = net.export(work / "roundtrip.onnx")
    if file_hash(copy) != schema.SOURCE_SHA256:
        raise AssertionError("Published graph did not round-trip byte-for-byte")
    return {
        "source_sha256": schema.SOURCE_SHA256,
        "export_sha256": file_hash(copy),
        "profile": profile(copy),
        "parity": parity(net, copy, images),
    }


def invalid_weights(plan, path):
    model = onnx.load_model_from_string(plan)
    changed = 0
    for v in model.graph.initializer:
        if v.name not in schema.ANCHOR_NAMES:
            v.raw_data = np.full(math.prod(v.dims), np.nan, dtype="<f4").tobytes()
            changed += 1
    if changed != 285:
        raise ValueError("Incomplete intervention")
    path.write_bytes(model.SerializeToString())
    return path


def independence(inputs, work):
    plan, _ = schema.extract(inputs["plan"], clean=True)
    bad = invalid_weights(plan, work / "altered.onnx")
    rejected = {
        "bad_in_full_mode": reject(lambda: Network(bad)),
        "empty_in_full_mode": reject(lambda: Network(inputs["plan"])),
    }
    broken = onnx.load_model_from_string(plan)
    anchor = next(v for v in broken.graph.initializer if v.name in schema.ANCHOR_NAMES)
    anchor.raw_data = b"\0" * len(anchor.raw_data)
    bad_anchor = work / "anchor.onnx"
    bad_anchor.write_bytes(broken.SerializeToString())
    rejected["changed_anchor_in_clean_mode"] = reject(
        lambda: Network(bad_anchor, clean=True)
    )
    hashes = {}
    for key, src in {**inputs, "all_285_payloads_nan": bad}.items():
        torch.manual_seed(SEED)
        net = Network(src, clean=True)
        state = state_hash(net)
        path = net.export(work / (key + "_clean.onnx"))
        if state != state_hash(net):
            raise ValueError("Export mutated trainable state")
        hashes[key] = {"state_sha256": state, "export_sha256": file_hash(path)}
        del net
    if len({tuple(v.values()) for v in hashes.values()}) != 1:
        raise ValueError("Learned-source dependence in clean mode")
    torch.manual_seed(SEED + 1)
    other = state_hash(Network(inputs["plan"], clean=True))
    if other == hashes["plan"]["state_sha256"]:
        raise ValueError("Random seed does not affect initialization")
    return {
        "same_seed": hashes,
        "different_seed_state_sha256": other,
        "refusals": rejected,
    }


def _bn(net):
    return [m for m in net.modules() if isinstance(m, nn.BatchNorm2d)]


def _loss(heads):
    # A synthetic scalar for gradient reachability. No claim of detector training.
    result = []
    for h in heads:
        b, _, s, _ = h.shape
        p = h.view(b, 3, 6, s, s)
        obj = p[:, :, 4]
        targets = torch.zeros_like(obj)
        targets[:, :, s // 2, s // 3] = 1
        objectness = F.binary_cross_entropy_with_logits(obj, targets)
        region = p[:, :, :, s // 2, s // 3]
        pos = F.softplus(-region[:, :, 4:]).mean()
        regression = F.smooth_l1_loss(p[:, :, :4], torch.zeros_like(p[:, :, :4]))
        result.append(regression + objectness + 0.01 * pos)
    return torch.stack(result).mean()


def step_test(net, count):
    bns = _bn(net)
    if len(bns) != 95:
        raise ValueError("Unexpected BN count")
    for b in bns:
        if (
            b.num_batches_tracked.item()
            or b.running_mean.count_nonzero().item()
            or torch.any(b.running_var != 1)
            or torch.any(b.weight != 1)
            or b.bias.count_nonzero().item()
        ):
            raise ValueError("Inherited BN affine values or moments")
    net.train()
    optim = torch.optim.SGD(net.parameters(), lr=0.001)
    rng = torch.Generator().manual_seed(41759)
    log = []
    seen = set()
    for _ in range(count):
        x = torch.rand(2, 3, 640, 640, generator=rng).requires_grad_()
        optim.zero_grad(set_to_none=True)
        heads = net(x)
        if [tuple(v.shape) for v in heads] != [(2, 18, n, n) for n in (160, 80, 40)]:
            raise ValueError("Incorrect raw logits")
        loss = _loss(heads)
        loss.backward()
        if not torch.isfinite(x.grad).all() or x.grad.abs().sum() == 0:
            raise ValueError("Missing input derivatives")
        alive = set()
        for name, p in net.named_parameters():
            if p.grad is None or not torch.isfinite(p.grad).all():
                raise ValueError("Missing/nonfinite gradient " + name)
            if p.grad.count_nonzero():
                alive.add(name)
        seen |= alive
        norm = nn.utils.clip_grad_norm_(net.parameters(), 5, error_if_nonfinite=True)
        optim.step()
        log.append(
            {
                "loss": loss.item(),
                "gradient_norm_before_clipping": norm.item(),
                "active_gradients": len(alive),
                "input_abs_grad_mean": x.grad.abs().mean().item(),
            }
        )
    if {m.num_batches_tracked.item() for m in bns} != {count}:
        raise ValueError("Incomplete BN updates")
    if any(not torch.isfinite(t).all() for t in net.state_dict().values()):
        raise ValueError("Nonfinite optimized state")
    if not all(
        any(k.startswith(f"model.{i}.") for k in seen)
        for i in (0, 2, 4, 6, 8, 13, 17, 21, 24, 27, 28, 30, 32, 34)
    ):
        raise ValueError("Disconnected trainable feature block")
    return {
        "steps": log,
        "batch": 2,
        "bn_updates_per_layer": count,
        "finite_parameter_gradients_per_step": len(list(net.parameters())),
        "nonzero_parameter_gradients_any_step": len(seen),
        "zero_gradient_parameters": sorted(set(dict(net.named_parameters())) - seen),
    }


def train_check(plan, source, work, samples, count):
    torch.manual_seed(SEED)
    net = Network(plan, clean=True)
    initial = work / "plan_clean.onnx"
    result = {
        "initial": parity(net, initial, samples),
        "training": step_test(net, count),
    }
    net.eval()
    state = state_hash(net)
    path = net.export(work / "updated.onnx")
    if state_hash(net) != state or file_hash(initial) == file_hash(path):
        raise ValueError("Invalid training/serialization state")
    profile_after = profile(path)
    if profile_after != profile(initial):
        raise ValueError("Changed inference computation")
    result.update(
        profile=profile_after,
        trained_state_sha256=state,
        export_sha256=file_hash(path),
        after_update=parity(net, path, samples),
    )
    loaded = Network(plan, clean=True)
    loaded.load_state_dict(net.state_dict(), strict=True)
    loaded.eval()
    if state != state_hash(loaded):
        raise ValueError("State round trip failed")
    restored = loaded.export(work / "resumed.onnx")
    if file_hash(restored) != file_hash(path):
        raise ValueError("Resumed export differs")
    del loaded
    # Exercise scratch-export -> inference-only Network -> ONNX.
    eval_copy = Network(path)
    if file_hash(eval_copy.export(work / "reload.onnx")) != file_hash(path):
        raise ValueError("Folded graph failed to round trip")
    result.update(resumed_identical=True, reloaded_identical=True)
    return result, dependencies(net, initial, path, source)


def save(path, content):
    return schema.write_bytes(
        path, (json.dumps(content, indent=2, allow_nan=False) + "\n").encode()
    )


def run(args):
    if args.steps < 1:
        raise ValueError("At least one synthetic update is required")
    torch.set_num_threads(1)
    samples = patterns()
    data = {"plan": args.plan}
    args.work.mkdir(parents=True, exist_ok=True)
    record = {
        "scope": "Synthetic CPU verification. No real images, labels, supervised training or detector AP.",
        "seed": SEED,
        "tolerances": TOLERANCE,
        "plan_sha256": file_hash(args.plan),
        "platform": platform.machine(),
        "torch": torch.__version__,
        "onnx": onnx.__version__,
        "onnxruntime": ort.__version__,
        "numpy": np.__version__,
        "script_sha256": {
            k: file_hash(HERE / k)
            for k in ["network.py", "yv2_schema.py", "diagnostics.py", "verify.py"]
        },
    }
    with tempfile.TemporaryDirectory(dir=args.work) as d:
        work = Path(d)
        if args.source is not None:
            data["release"] = args.source
            record["release"] = baseline(args.source, work, samples)
            print("Exact release round trip and native-output parity", flush=True)
        record["isolation"] = independence(data, work)
        print(
            "Weight-free, poisoned and optional release initialization agree",
            flush=True,
        )
        state, audit = train_check(args.plan, args.source, work, samples, args.steps)
        record["scratch"] = state
        if "release" in record and state["profile"] != record["release"]["profile"]:
            raise ValueError("Deployment graph changed")
    record["coverage"] = audit["coverage"]
    record["profile_unchanged"] = True
    save(args.report / "dependencies.json", audit)
    save(args.report / "verification.json", record)
    print(record["scratch"]["training"], flush=True)
    print(record["coverage"], flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--plan", type=Path, required=True)
    p.add_argument("--source", type=Path)
    p.add_argument("--work", type=Path, required=True)
    p.add_argument("--report", type=Path, required=True)
    p.add_argument("--steps", type=int, default=2)
    run(p.parse_args())
