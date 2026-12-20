"""Unlabelled response distillation on WIDER training images only. Never reads annotation files."""

import hashlib
import json
import subprocess
from copy import deepcopy
from math import cos, pi
from pathlib import Path
from time import monotonic
from zipfile import ZipFile

import cv2
import numpy as np
import torch
from graph import read
from student import Observe, loss, student, teacher
from torch import nn
from torch.nn import functional as F

cv2.setNumThreads(1)
torch.set_num_threads(2)
TAPS = [4, 11, 24, 37, 61, 75, 86, 99, 112, 113, 114, 115]
CFG = json.loads(Path("spec.json").read_text())
START = monotonic()


def emit(kind, **kw):
    print(
        json.dumps(
            {"phase": kind, "elapsed": round(monotonic() - START, 2), **kw},
            allow_nan=False,
        ),
        flush=True,
    )


def digest(path):
    with Path(path).open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def fetch(key):
    url, sha = CFG[key]
    dst = Path(key)
    if not dst.exists():
        subprocess.run(
            ["curl", "-fsSL", "--retry", "3", "--max-time", "350", url, "-o", dst],
            check=True,
        )
    if digest(dst) != sha:
        raise ValueError(key)
    return dst


def frame(data):
    im = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR)
    h, w = im.shape[:2]
    scale = 640 / max(h, w)
    sw, sh = max(1, round(w * scale)), max(1, round(h * scale))
    x, y = (640 - sw) // 2, (640 - sh) // 2
    z = np.full((640, 640, 3), 114, np.uint8)
    z[y : y + sh, x : x + sw] = cv2.resize(im, (sw, sh))[:, :, ::-1]
    return z


def load_images():
    file = fetch("wider.zip")
    names = CFG["fit"] + CFG["monitor"]
    if len(names) != len(set(names)):
        raise ValueError("Duplicate inputs")
    z = np.memmap(
        "calibration.dat", mode="w+", dtype=np.uint8, shape=(len(names), 640, 640, 3)
    )
    with ZipFile(file) as archive:
        for i, name in enumerate(names):
            z[i] = frame(archive.read("WIDER_train/images/" + name))
            if i % 2048 == 0:
                emit("images", loaded=i + 1)
    z.flush()
    return torch.from_numpy(z)


def sample(imgs, ids, rng=None):
    b = imgs[ids].to("cuda", non_blocking=True).permute(0, 3, 1, 2).float().div_(255.0)
    if rng is None:
        return b
    if rng.random() < 0.5:
        b = torch.flip(b, (3,))
    if rng.random() < 0.75:
        # Integer jitter does not change input resolution.
        u, v = rng.integers(0, 33, size=2)
        b = F.pad(b, (16, 16, 16, 16), value=114 / 255.0)[
            :, :, u : u + 640, v : v + 640
        ]
    if rng.random() < 0.6:
        gamma = torch.empty(len(ids), 1, 1, 1, device="cuda").uniform_(0.8, 1.2)
        offsets = torch.empty(len(ids), 3, 1, 1, device="cuda").uniform_(-0.055, 0.055)
        b = (b * gamma + offsets).clamp_(0.0, 1.0)
    return b.contiguous(memory_format=torch.channels_last)


def run():
    seed = CFG["seed"]
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    torch.backends.cudnn.allow_tf32 = True
    torch.backends.cuda.matmul.allow_tf32 = False
    gpu = torch.cuda.get_device_name()
    mem = torch.cuda.get_device_properties(0).total_memory / 1.0e9
    dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
    bs = 16 if mem >= 20 else 8
    emit("start", gpu=gpu, batch=bs, precision=str(dtype), mem=mem)
    root = fetch("teacher.onnx")
    spec = read(root)
    mentor = teacher(spec, TAPS).to("cuda", memory_format=torch.channels_last)
    imgs = load_images()
    fit = len(CFG["fit"])
    obs = Observe()
    for i in range(0, 96, 4):
        with torch.no_grad():
            mentor(sample(imgs, list(range(i, i + 4))), observe=obs)
    emit("moments", images=96)
    net, ids, cost = student(spec, TAPS, obs, CFG["goal"], "cuda")
    del obs
    torch.cuda.empty_cache()
    emit("project", cost=cost)
    net.train()
    bns = [m for m in net.modules() if isinstance(m, nn.BatchNorm2d)]
    with torch.no_grad():
        for n in bns:
            n.momentum = None
        for i in range(16):
            net(sample(imgs, rng.integers(fit, size=bs)))
        for n in bns:
            n.momentum = 0.04
    ema = deepcopy(net).eval().requires_grad_(False)
    emit("initialized")

    @torch.no_grad()
    def evaluate(m):
        metric = []
        for start in range(fit, len(imgs), 8):
            xx = sample(imgs, list(range(start, min(start + 8, len(imgs)))))
            with torch.autocast("cuda", dtype=dtype):
                r, h = mentor(xx, features=True)
                a, g = m(xx, features=True)
            value, pieces = loss(a, r, g, h, ids, 1)
            metric.append(torch.cat([value[None], pieces]))
        return torch.stack(metric).mean(0).cpu().tolist()

    trace = []

    def write_model(step):
        metrics = evaluate(ema)
        trace.append({"step": step, "monitor": metrics})
        emit("monitor", step=step, values=metrics)
        if not np.isfinite(metrics).all():
            raise ValueError("Non-finite model")
        ema.export("student.onnx")
        report = {
            "step": step,
            "examples": step * bs,
            "n_fit": fit,
            "n_monitor": len(imgs) - fit,
            "conv_mac": cost,
            "teacher_sha256": digest(root),
            "sha256": digest("student.onnx"),
            "trace": trace,
            "gpu": gpu,
            "batch": bs,
            "precision": str(dtype),
            "elapsed": monotonic() - START,
            "peak_gb": round(torch.cuda.max_memory_allocated() / 1.0e9, 3),
            "seed": seed,
            "labels_used": False,
            "torch": str(torch.__version__),
        }
        Path("result.json").write_text(
            json.dumps(report, allow_nan=False, indent=2) + "\n"
        )

    write_model(0)
    # Fused AdamW on normalized filters. The four optimizer groups keep
    # readout calibration stable and cap drift in the stem.
    groups = [[], [], [], []]
    for name, p in net.named_parameters():
        if name.startswith("readouts."):
            groups[3].append(p)
        elif p.ndim < 2:
            groups[2].append(p)
        elif int(name.split(".")[1]) < 4:
            groups[0].append(p)
        else:
            groups[1].append(p)
    opt = torch.optim.AdamW(
        [
            {"params": g, "weight_decay": 0.008 if i < 2 else 0.0}
            for i, g in enumerate(groups)
        ],
        lr=0.00035,
        betas=(0.9, 0.99),
        eps=1.0e-7,
        fused=True,
    )
    scaler = torch.amp.GradScaler(
        "cuda", init_scale=64.0, enabled=dtype == torch.float16
    )
    live = [p.detach() for p in net.parameters()] + [
        b for b in net.buffers() if b.is_floating_point()
    ]
    shadow = list(ema.parameters()) + [
        b for b in ema.buffers() if b.is_floating_point()
    ]
    count = CFG["steps"]
    indices = np.empty(0, dtype=int)
    progress = monotonic()
    for step in range(1, count + 1):
        if len(indices) < bs:
            indices = rng.permutation(fit)
        batch = sample(imgs, indices[:bs], rng)
        indices = indices[bs:]
        lr = min(1.0, (step + 10) / 160.0) * (
            0.045 + 0.955 * (0.5 + 0.5 * cos(pi * step / count))
        )
        for group, rate in zip(
            opt.param_groups, (0.00016, 0.00048, 0.001, 0.00013), strict=True
        ):
            group["lr"] = rate * lr
        opt.zero_grad(set_to_none=True)
        with torch.autocast("cuda", dtype=dtype):
            with torch.no_grad():
                ref, ref_h = mentor(batch, features=True)
            out, h = net(batch, features=True)
        value, terms = loss(out, ref, h, ref_h, ids, min(1.0, step / (0.45 * count)))
        scaler.scale(value).backward()
        scaler.unscale_(opt)
        norm = nn.utils.clip_grad_norm_(net.parameters(), 10.0)
        scaler.step(opt)
        scaler.update()
        del ref, ref_h, out, h, batch
        if step % 4 == 0:
            with torch.no_grad():
                torch._foreach_lerp_(shadow, live, max(0.025, 4 / (step * 0.3 + 4)))
        if step in (1, 32, 128) or step % 256 == 0:
            emit(
                "training",
                step=step,
                loss=float(value.detach()),
                terms=terms.tolist(),
                norm=float(norm),
                steps_per_second=round(step / (monotonic() - progress), 2),
            )
        if step in (256, 1024, count) or step % 2048 == 0:
            write_model(step)
        if step % 128 == 0 and monotonic() - START > CFG["time_limit"]:
            emit("time_limit", step=step)
            write_model(step)
            break
    emit("trained", step=step)


if __name__ == "__main__":
    run()
