"""Conventional WIDER train-only control, with zero pretrained initializers.

This is the pretraining recipe for a new target, separate from every adapter.
The monitor pool is solely a diagnostic and cannot select the output.
"""

import json
import math
import subprocess
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from hashlib import file_digest
from pathlib import Path
from time import monotonic

import cv2
import numpy as np
import torch

if __package__:
    from ..retrain.network import Network, native_outputs
    from ..retrain.training_tools import make_ema
    from . import images, targets
else:
    import images
    import targets
    from network import Network, native_outputs
    from training_tools import make_ema

START = monotonic()


def emit(phase, **kw):
    print(
        json.dumps(
            dict(phase=phase, elapsed=round(monotonic() - START, 2), **kw),
            allow_nan=False,
        ),
        flush=True,
    )


def sha(path):
    with Path(path).open("rb") as f:
        return file_digest(f, "sha256").hexdigest()


def load_data(cfg):
    if sha("labels.json") != cfg["labels_sha256"]:
        raise RuntimeError("Supervision manifest changed")
    labels = json.loads(Path("labels.json").read_text())
    if set(labels) != {"fit", "monitor"} or any(
        not k.endswith(".jpg") or ".." in k for g in labels.values() for k in g
    ):
        raise ValueError("Malformed training input")
    f = Path("wider.zip")
    if not f.exists():
        subprocess.run(
            ["curl", "-fsSL", "--retry", "3", "--max-time", "360", cfg["url"], "-o", f],
            check=True,
        )
    if sha(f) != cfg["sha256"]:
        raise RuntimeError("Training archive changed")
    return images.load(f, labels, emit)


def outputs(pred, boxes):
    """Greedy validation with continuous IoU, no ignored regions, train monitor only."""
    probs = pred[:, 4] * pred[:, 5]
    ids = np.flatnonzero(probs > 0.05)
    if len(ids) > 5000:
        ids = ids[np.argsort(-probs[ids], kind="stable")[:5000]]
    p = pred[ids, :4].copy()
    p[:, :2] -= p[:, 2:] * 0.5
    n = len(boxes)
    if len(p) == 0:
        return [], n
    indices = np.asarray(cv2.dnn.NMSBoxes(p, probs[ids], 0.05, 0.4), dtype=int).ravel()[
        :750
    ]
    p[:, 2:] += p[:, :2]
    gt = (boxes[:, 2:] - boxes[:, :2]).prod(1)
    used = np.zeros(n, bool)
    records = []
    for i in indices:
        q = p[i]
        common = (
            (np.minimum(q[2:], boxes[:, 2:]) - np.maximum(q[:2], boxes[:, :2]))
            .clip(0)
            .prod(1)
        )
        overlap = common / (gt + np.prod(q[2:] - q[:2]) - common).clip(min=1e-6)
        ok = False
        if n:
            j = np.argmax(overlap)
            ok = not used[j] and overlap[j] >= 0.5
            if ok:
                used[j] = True
        records.append((probs[ids[i]], int(ok)))
    return records, n


@torch.no_grad()
def monitor(net, cache, n, bs, dtype):
    actual = 0
    records = []
    for i in range(n, len(cache), bs):
        a, q = images.batch(cache, n, range(i, min(i + bs, len(cache))), None, 0.0)
        data = images.prepare(a, "cuda", False)
        with torch.autocast("cuda", dtype=dtype):
            heads = net(data)
        rows = native_outputs([h.float() for h in heads])[0].cpu().numpy()
        if not np.isfinite(rows).all():
            raise FloatingPointError("Nonfinite monitor predictions")
        for p, t in zip(rows, q, strict=True):
            pred, amt = outputs(p, t)
            actual += amt
            records.extend(pred)
    if not records:
        return {"ap": 0.0, "rec": 0.0, "detections": 0, "ground_truth": actual}
    score, tp = np.asarray(records).T
    pos = tp[np.argsort(-score, kind="stable")]
    c = pos.cumsum()
    prec = np.maximum.accumulate((c / np.arange(1, len(c) + 1))[::-1])[::-1]
    return {
        "ap": float(prec @ pos / max(1, actual)),
        "rec": float(c[-1] / max(1, actual)),
        "detections": len(c),
        "ground_truth": actual,
    }


def schedule(step, total, n_per, peak):
    warm = min(3 * n_per, max(total // 8, 1))
    phase = max(0, (step - warm) / max(total - warm, 1))
    return (
        peak
        * min(1.0, (step + 8) / warm)
        * (0.025 + 0.975 * 0.5 * (1 + math.cos(math.pi * phase)))
    )


def optimizer(net, peak, cuda):
    groups = [[], []]
    for p in net.parameters():
        groups[int(p.ndim < 2)].append(p)
    return torch.optim.AdamW(
        [
            {"params": p, "weight_decay": 0.008 if i == 0 else 0.0}
            for i, p in enumerate(groups)
        ],
        lr=peak,
        betas=(0.9, 0.999),
        eps=1e-7,
        fused=cuda,
    )


def epoch_batches(pool, cache, n, epoch, cfg):
    rng = np.random.default_rng([cfg["seed"], epoch])
    bs = cfg["batch"]
    order = rng.permutation(n)[: n // bs * bs].reshape(-1, bs)
    queue = deque()
    for i, indices in enumerate(order):
        phase = (epoch + i / len(order)) / cfg["epochs"]
        queue.append(
            pool.submit(
                images.batch, cache, n, indices, int(rng.integers(2**63 - 1)), phase
            )
        )
        if len(queue) >= 5:
            yield queue.popleft().result()
    while queue:
        yield queue.popleft().result()


def ema_pair(net):
    return [v.detach() for v in net.parameters()] + [
        v for v in net.buffers() if v.dtype.is_floating_point
    ]


def run():
    cfg = json.loads(Path("spec.json").read_text())
    torch.set_num_threads(1)
    torch.backends.cudnn.allow_tf32 = True
    torch.manual_seed(cfg["seed"])
    dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
    gpu = torch.cuda.get_device_name()
    gb = torch.cuda.get_device_properties(0).total_memory / 1e9
    bs = cfg["batch"]
    emit("start", gpu=gpu, GB=gb, batch=bs, dtype=str(dtype))
    model = Network("yv2.structure.gz", clean=True)
    model = model.to("cuda", memory_format=torch.channels_last)
    ema = make_ema(model)
    peak = cfg["peak_lr"]
    opt = optimizer(model, peak, True)
    scaler = torch.amp.GradScaler(
        "cuda", init_scale=128.0, enabled=dtype == torch.float16
    )
    trace = []
    start = 0
    if cfg["previous"]:
        if sha("resume.pt") != cfg["previous"]:
            raise ValueError("Unknown checkpoint")
        state = torch.load("resume.pt", map_location="cpu", weights_only=True)
        if state["run"] != cfg["run"]:
            raise ValueError("Recipe mismatch")
        model.load_state_dict(state["model"])
        ema.load_state_dict(state["ema"])
        opt.load_state_dict(state["opt"])
        if scaler.is_enabled() and state["scaler"]:
            scaler.load_state_dict(state["scaler"])
        start = state["epoch"]
        trace = state["trace"]
        del state
    shadow, live = ema_pair(ema), ema_pair(model)
    assert len(shadow) == len(live) == 489
    cache, n = load_data(cfg)
    per = n // bs
    total = cfg["epochs"] * per
    if start >= cfg["stop"] or cfg["stop"] > cfg["epochs"]:
        raise ValueError("Epoch boundaries")
    emit("ready", n=n, per=per, start=start, stop=cfg["stop"], steps=total)
    wall = monotonic()
    step = start * per

    def save(epoch):
        checkpoint = {
            "run": cfg["run"],
            "epoch": epoch,
            "model": model.state_dict(),
            "ema": ema.state_dict(),
            "opt": opt.state_dict(),
            "scaler": scaler.state_dict(),
            "trace": trace,
        }
        torch.save(checkpoint, "next.pt")
        Path("next.pt").replace("save.pt")
        ema.export("source.onnx")
        report = {
            "epoch": epoch,
            "step": step,
            "total": total,
            "run": cfg["run"],
            "trace": trace,
            "peak_vram_gb": float(round(torch.cuda.max_memory_allocated() / 1.0e9, 3)),
            "gpu": gpu,
            "n_fit": n,
            "n_monitor": len(cache) - n,
            "precision": str(dtype),
            "batch": bs,
            "torch": str(torch.__version__),
            "opencv": cv2.__version__,
            "seed": cfg["seed"],
            "source_sha256": sha("source.onnx"),
            "state_sha256": sha("save.pt"),
            "actual_seconds": round(monotonic() - START, 2),
        }
        Path("result.json").write_text(
            json.dumps(report, allow_nan=False, indent=2) + "\n"
        )
        emit(
            "saved",
            epoch=epoch,
            step=step,
            vram=report["peak_vram_gb"],
            sha=report["source_sha256"],
        )

    with ThreadPoolExecutor(3) as pool:
        for epoch in range(start, cfg["stop"]):
            torch.manual_seed(cfg["seed"] + epoch + 1)
            t0 = monotonic()
            sums = torch.zeros(4, device="cuda")
            for batch, (z, t) in enumerate(epoch_batches(pool, cache, n, epoch, cfg)):
                step += 1
                x = images.prepare(z, "cuda", True)
                t = [v.to("cuda", non_blocking=True) for v in t]
                lr = schedule(step, total, per, peak)
                for group in opt.param_groups:
                    group["lr"] = lr
                opt.zero_grad(set_to_none=True)
                with torch.autocast("cuda", dtype=dtype):
                    raw = model(x)
                loss, parts = targets.objective(raw, t, step / total)
                scaler.scale(loss).backward()
                scaler.unscale_(opt)
                norm = torch.nn.utils.clip_grad_norm_(model.parameters(), 10.0)
                scaler.step(opt)
                scaler.update()
                sums += parts
                if step % 2 == 0:
                    with torch.no_grad():
                        torch._foreach_lerp_(
                            shadow, live, max(0.001, 2.0 / (2.0 + step * 0.20))
                        )
                if (epoch == start and batch in (0, 16, 64)) or batch % 160 == 159:
                    emit(
                        "step",
                        step=step,
                        lr=lr,
                        terms=parts.tolist(),
                        norm=float(norm),
                        ips=round(bs * (step - start * per) / (monotonic() - wall), 1),
                    )
                del x, z, raw, t
            e = epoch + 1
            record = {
                "epoch": e,
                "step": step,
                "terms": (sums / per).tolist(),
                "lr": lr,
                "seconds": round(monotonic() - t0, 3),
            }
            stop = e == cfg["stop"] or monotonic() - START >= cfg["time_limit"]
            if e in (1, 2, 4, 8) or e % 8 == 0 or stop:
                record["monitor"] = monitor(ema, cache, n, min(bs, 16), dtype)
            trace.append(record)
            emit("epoch", **record)
            if stop or e == 1 or e % 4 == 0:
                save(e)
            if stop:
                break
    emit("finish", step=step)


if __name__ == "__main__":
    run()
