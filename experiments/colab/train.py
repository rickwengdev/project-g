"""Compute-matched, paired-domain training. No access to blind images or labels."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from time import monotonic
from zipfile import ZipFile

import cv2
import numpy as np
import onnx
import torch
from onnx import numpy_helper
from torch import nn
from torch.nn import functional as F

if __package__:
    from .graph import BOX, DetectorGraph
else:
    from graph import BOX, DetectorGraph

DOMAINS = ("wider", "ufdd")
SEED = 240595
cv2.setNumThreads(1)


def log(event, **kw):
    print(json.dumps({"stage": event, **kw}, allow_nan=False), flush=True)


def sha(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def init_model(folder, info):
    stock = folder / "stock.onnx"
    model = onnx.load(stock)
    with np.load(folder / "head.npz") as frozen:
        assert set(frozen.files) == {BOX, BOX.replace("weight", "bias")}
        for t in model.graph.initializer:
            if t.name in frozen:
                t.CopyFrom(numpy_helper.from_array(frozen[t.name], t.name))
    path = folder / "motion.onnx"
    path.write_bytes(model.SerializeToString())
    if sha(path) != info["init_sha"]:
        raise ValueError("Unexpected initial checkpoint")
    return path


def prepare(root, local):
    info = json.loads((root / "inputs.json").read_text())
    if local:
        prior = root.parent
        paths = {
            "stock.onnx": prior / "frontier/scrfd34plain.onnx",
            "wider.zip": prior / "single/train.zip",
            "ufdd.zip": prior / "direction/images.zip",
        }
    else:
        import subprocess

        paths = {k: root / k for k in info["files"]}
        for key, (url, digest) in info["files"].items():
            path = paths[key]
            if not path.exists():
                log("fetch", key=key)
                tmp = path.with_suffix(".part")
                subprocess.run(
                    ["curl", "-fsSL", "--retry", "2", "--max-time", "240", url, "-o", str(tmp)],
                    check=True,
                )
                if sha(tmp) != digest:
                    raise ValueError(key)
                tmp.replace(path)
    for key, p in paths.items():
        if sha(p) != info["files"][key][1]:
            raise ValueError("Asset mismatch: " + key)
    source = prior / "robust/motion.onnx" if local else init_model(root, info)
    if sha(source) != info["init_sha"]:
        raise ValueError("Wrong source")
    return source, info["records"], {k: ZipFile(paths[k + ".zip"]) for k in DOMAINS}


def load_frame(archive, record):
    member, gt, valid = record
    img = cv2.imdecode(np.frombuffer(archive.read(member), np.uint8), cv2.IMREAD_COLOR)
    h, w = img.shape[:2]
    r = 640 / max(h, w)
    width, height = max(1, round(r * w)), max(1, round(r * h))
    x, y = (640 - width) // 2, (640 - height) // 2
    canvas = np.zeros((640, 640, 3), np.uint8)
    canvas[y : y + height, x : x + width] = cv2.resize(img, (width, height))[:, :, ::-1]
    boxes = np.asarray(gt, "f").reshape(-1, 4) * r
    boxes[:, 2:] += boxes[:, :2]
    boxes += [x, y, x, y]
    return canvas, boxes, np.asarray(valid, bool), r


def batch(archive, records, device):
    frames = [load_frame(archive, r) for r in records]
    images = torch.from_numpy(np.stack([im for im, *_ in frames])).to(device).permute(0, 3, 1, 2)
    n = max(1, max(len(f[1]) for f in frames))
    gt = np.zeros((len(records), n, 4), "f")
    valid = np.zeros((len(records), n), bool)
    for i, (_, b, v, _) in enumerate(frames):
        gt[i, : len(b)] = b
        valid[i, : len(v)] = v
    return (
        (images.float() - 127.5) / 128,
        torch.from_numpy(gt).to(device),
        torch.from_numpy(valid).to(device),
        torch.tensor([f[-1] for f in frames], device=device, dtype=torch.float32),
    )


def priors(device):
    entries = []
    for step in (8, 16, 32):
        y, x = torch.meshgrid(
            torch.arange(640 // step, device=device),
            torch.arange(640 // step, device=device),
            indexing="ij",
        )
        entries.append(
            torch.stack((x, y, torch.ones_like(x)), 2).reshape(-1, 3).repeat_interleave(2, 0) * step
        )
    return torch.cat(entries).float()


def locations(d, grid):
    center, step = grid[..., :2], grid[..., 2:]
    return torch.cat((center - d[..., :2] * step, center + d[..., 2:] * step), -1)


def gather(x, idx):
    return x.gather(1, idx[..., None].expand(-1, -1, x.shape[-1]))


def match(boxes, gt, valid, pixel):
    lo = torch.maximum(boxes[:, :, None, :2], gt[:, None, :, :2])
    hi = torch.minimum(boxes[:, :, None, 2:], gt[:, None, :, 2:])
    inter = (hi - lo + pixel[:, None, None, None]).clamp_min(0).prod(-1)

    def area(z):
        return (z[..., 2:] - z[..., :2] + pixel[:, None, None]).clamp_min(0).prod(-1)

    area_gt = area(gt)
    iou = inter / (area(boxes)[:, :, None] + area_gt[:, None] - inter).clamp_min(1.0e-6)
    iou = iou.masked_fill((gt[..., 2:] <= gt[..., :2]).any(-1)[:, None, :], 0.0)
    values, which = iou.max(-1)
    keep = (values < 0.4) | valid.gather(1, which)
    return values, keep, gather(gt, which), iou


class ContrastGate(nn.Module):
    """Nonlinear, training-only localization-quality teacher."""

    def __init__(self):
        super().__init__()
        self.proj = nn.Sequential(nn.LayerNorm(512), nn.Linear(512, 64), nn.SiLU())
        self.gate = nn.Linear(256, 64)
        self.out = nn.Linear(64, 2)
        nn.init.zeros_(self.out.weight)
        nn.init.zeros_(self.out.bias)

    def forward(self, h, which):
        _, d = h.chunk(2, -1)
        features = self.proj(h) * torch.sigmoid(self.gate(d))
        return 0.75 * torch.tanh(self.out(features).gather(-1, (which % 2).unsqueeze(-1)).squeeze(-1))


def targets(reference, example, grid, limit=512):
    images, gt, valid, pixel = example
    with torch.no_grad():
        logits, dist, h = reference(images, taps=True)
        base, idx = logits.float().topk(limit, dim=1)
        old = gather(dist.float(), idx)
        anchors = grid[idx]
        iou, keep, truth, _ = match(locations(old, anchors), gt, valid, pixel)
        quality = torch.where(iou >= 0.5, 0.35 + 0.65 * iou, torch.zeros_like(iou))
        quality = torch.where((iou > 0.3) & (iou < 0.5), 0.25 * iou, quality)
        offsets = (
            torch.cat((anchors[..., :2] - truth[..., :2], truth[..., 2:] - anchors[..., :2]), -1)
            / anchors[..., 2:]
        )
        local = []
        for level in h:
            avg = F.avg_pool2d(level, 3, 1, 1, count_include_pad=True)
            local.append(torch.cat((level, level - avg), 1).flatten(2).transpose(1, 2))
        hidden = gather(torch.cat(local, 1), idx // 2)
        hard = 1 + 3 * base.sigmoid() * (iou < 0.35) + 2 * (iou >= 0.5)
        weight = hard * keep.float()
        weight = weight / weight.sum(1, keepdim=True).clamp_min(1.0)
        return idx, base, old, quality, offsets, weight, hidden, iou, keep, logits.float(), dist.float()


def teacher_step(net, opt, t):
    idx, base, _, q, _, wt, h, *_ = t
    z = net(h, idx)
    loss = (
        ((F.binary_cross_entropy_with_logits(base + z, q, reduction="none") + 0.12 * z.square()) * wt)
        .sum(1)
        .mean()
    )
    opt.zero_grad(set_to_none=True)
    loss.backward()
    opt.step()
    with torch.no_grad():
        return net(h, idx).detach()


def objective(net, example, t, delta, distill=True):
    idx, base, old, q, target, wt, _, iou, keep, original_z, original_box = t
    logits, dist, _ = net(example[0], taps=True)
    z = logits.float().gather(1, idx)
    d = gather(dist.float(), idx)
    # Soft teacher responses plus true matched pairs. The nonlinear gate never
    # enters the exported graph; the baseline also regularizes unseen locations.
    gap = z - base
    bce = F.binary_cross_entropy_with_logits(z, q, reduction="none")
    loss = ((bce + 0.12 * gap.square()) * wt).sum(1).mean()
    if distill:
        loss += 0.8 * ((gap - delta).square() * wt).sum(1).mean()
    loss += 0.008 * (logits.float() - original_z).square().mean()
    loss += 0.01 * (dist.float() - original_box).square().mean()
    pos = ((iou >= 0.5) & keep).float()
    size = old.mean(-1, keepdim=True).clamp_min(0.5)
    correction = F.smooth_l1_loss((d - old) / size, (target - old) / size, beta=0.10, reduction="none")
    box = ((correction + 0.7 * ((d - old) / size).square()).mean(-1) * pos).sum() / pos.sum().clamp_min(
        1
    )
    positive = (iou >= 0.5) & keep
    negative = (iou < 0.3) & keep
    # Within-image ranking for nearby scores only.
    p = z[:, :128]
    use = (
        positive[:, :128, None]
        & negative[:, None, :128]
        & ((base[:, :128, None] - base[:, None, :128]).abs() < 0.8)
    )
    pair = (F.softplus(p[:, None, :] - p[:, :, None]) * use).sum() / use.sum().clamp_min(1)
    return loss + 0.25 * box + 0.10 * pair


def project_pair(first, second, enabled=True):
    # Symmetric two-task PCGrad using the unmodified gradients for both projections.
    dot = sum((a * b).sum() for a, b in zip(first, second, strict=True))
    n1 = sum(a.square().sum() for a in first).clamp_min(1e-15)
    n2 = sum(b.square().sum() for b in second).clamp_min(1e-15)
    conflict = dot.clamp_max(0.0) if enabled else dot * 0.0
    merged = [
        0.5 * ((1 - conflict / n1) * a + (1 - conflict / n2) * b)
        for a, b in zip(first, second, strict=True)
    ]
    return merged, dot / (n1 * n2).sqrt()


def assess(model, records, archives, n, bsize, device, grid):
    """Small development proxy only. No blind scores or official AP in this search."""
    output = {}
    model.eval()
    with torch.inference_mode():
        for domain in DOMAINS:
            rows = records[domain + "_dev"][:n]
            totals = []
            for i in range(0, len(rows), bsize):
                example = batch(archives[domain], rows[i : i + bsize], device)
                x, gt, valid, pixel = example
                logits, dist, _ = model(x, taps=True)
                z, ids = logits.topk(512, dim=1)
                values, keep, _, overlaps = match(
                    locations(gather(dist, ids), grid[ids]), gt, valid, pixel
                )
                q = torch.where(values >= 0.5, 0.35 + 0.65 * values, torch.zeros_like(values))
                # One error surface for all candidates. Penalize top background scores.
                ce = F.binary_cross_entropy_with_logits(z, q, reduction="none")
                numer = (ce * keep).sum(1) / keep.sum(1).clamp_min(1)
                false = z.sigmoid().masked_fill(~keep | (values >= 0.5), 0).amax(1)
                # Reward coverage per truth, so dropping all hard positives cannot win.
                hit = ((overlaps >= 0.5) & (z.sigmoid()[:, :, None] >= 0.3)).any(1)
                missed = ((~hit) & valid).sum(1) / valid.sum(1).clamp_min(1)
                totals.append(torch.stack((numer, false, missed), 1))
            ce, fp, miss = torch.cat(totals).mean(0).tolist()
            output[domain] = {
                "bce": ce,
                "peak_false": fp,
                "miss_rate": miss,
                "risk": ce + 0.1 * fp + 0.8 * miss,
            }
    return output


def search(net, records, archives, n, bsize, device, grid):
    candidates = [(1, 1, 1), (2, 1, 1), (1, 2, 1), (1, 1, 2)]
    results = []
    for pattern in candidates:
        net.dilation = pattern
        report = assess(net, records, archives, n, bsize, device, grid)
        risks = [report[k]["risk"] for k in DOMAINS]
        row = {"dilation": pattern, "dev": report, "value": max(risks) + 0.25 * sum(risks)}
        results.append(row)
        log("topology", **row)
    net.dilation = min(results, key=lambda r: r["value"])["dilation"]
    return results


def save_update(net, source, dest):
    final = dest / "student.onnx"
    model = net.export(final)
    init = onnx.load(source)
    keys = []
    changes = {}
    for p, q in zip(init.graph.initializer, model.graph.initializer, strict=True):
        if p != q:
            keys.append(p.name)
            changes[p.name] = numpy_helper.to_array(q)
    np.savez_compressed(dest / "weights.npz", **changes)
    return {
        "onnx_sha256": sha(final),
        "updated": len(keys),
        "delta_bytes": (dest / "weights.npz").stat().st_size,
    }


def train(args):
    start = monotonic()
    root = Path(args.folder)
    torch.manual_seed(SEED)
    rng = np.random.default_rng(SEED)
    device = torch.device(args.device)
    if device.type == "cuda":
        torch.backends.cudnn.allow_tf32 = False
    else:
        torch.set_num_threads(2)
    source, records, archives = prepare(root, args.local)
    grid = priors(device)
    model = DetectorGraph(source, branches=True).to(device)
    log(
        "ready",
        device=str(device),
        gpu=torch.cuda.get_device_name() if device.type == "cuda" else "CPU",
        vram_gib=torch.cuda.get_device_properties(0).total_memory / 2**30
        if device.type == "cuda"
        else None,
    )
    # Independent deterministic ordering for the development screening subset.
    for domain in DOMAINS:
        part = domain + "_dev"
        np.random.default_rng(SEED + 1).shuffle(records[part])
    choices = search(model, records, archives, args.search_n, args.batch, device, grid)
    if args.fixed_topology:
        model.dilation = (1, 1, 1)
    teacher = DetectorGraph(source).to(device).eval().requires_grad_(False)
    gate = ContrastGate().to(device)
    gate_opt = torch.optim.AdamW(gate.parameters(), lr=0.002)
    groups = [[], [], []]
    for name, key in model.alias.items():
        p = model.weights[key]
        if not p.requires_grad:
            continue
        g = 2 if name.startswith("bbox_head.stride_cls") else 1 if name.startswith("bbox_head.") else 0
        groups[g].append(p)
    groups[1].extend([model.direct, model.near])
    params = [item for group in groups for item in group]
    optimizer = torch.optim.AdamW(
        [{"params": v, "lr": lr} for v, lr in zip(groups, [2.0e-7, 2.0e-6, 1.0e-5], strict=True)],
        weight_decay=1e-4,
    )
    history = []
    order = {k: rng.permutation(len(records[k + "_fit"])) for k in DOMAINS}
    if args.steps * args.batch > min(map(len, order.values())):
        raise ValueError("Need more unique training examples")
    model.train()
    tick = monotonic()
    for step in range(args.steps):
        if monotonic() - start > args.max_seconds:
            log("wall_limit", completed=step)
            break
        grads = []
        losses = []
        for domain in DOMAINS:
            batch_ids = order[domain][step * args.batch : (step + 1) * args.batch]
            example = batch(archives[domain], [records[domain + "_fit"][j] for j in batch_ids], device)
            target = targets(teacher, example, grid)
            residual = teacher_step(gate, gate_opt, target)
            loss = objective(model, example, target, residual, distill=not args.no_distill)
            losses.append(float(loss.detach()))
            grads.append(torch.autograd.grad(loss, params))
        adjusted, cos = project_pair(*grads, enabled=not args.no_project)
        optimizer.zero_grad(set_to_none=True)
        for p, g in zip(params, adjusted, strict=True):
            p.grad = g
        norm = nn.utils.clip_grad_norm_(params, 1.0, error_if_nonfinite=True)
        optimizer.step()
        row = {
            "step": step + 1,
            "loss": losses,
            "cosine": float(cos),
            "norm": float(norm),
            "seconds": round(monotonic() - tick, 3),
        }
        history.append(row)
        if not step or (step + 1) % 8 == 0 or step + 1 == args.steps:
            log("step", **row)
        del adjusted, grads, target, example, loss
    if not history:
        raise RuntimeError("No training steps completed")
    train_seconds = monotonic() - tick
    holdout = {domain + "_dev": records[domain + "_dev"][args.search_n :] for domain in DOMAINS}
    valid = {}
    for key, net in (("baseline", teacher), ("student", model)):
        valid[key] = assess(net, holdout, archives, args.check_n, args.batch, device, grid)
        log("paired_dev", model=key, results=valid[key])
    result = save_update(model, source, root)
    # The independent validation phase loads all exported tensors from disk.
    report = {
        "seed": SEED,
        "batch_per_domain": args.batch,
        "steps": len(history),
        "search_per_domain": args.search_n,
        "dilation": model.dilation,
        "search": choices,
        "updated_parameters": sum(p.numel() for p in params),
        "pcgrad": not args.no_project,
        "nonlinear_distillation": not args.no_distill,
        "conflicts": sum(t["cosine"] < 0 for t in history),
        "examples": 2 * len(history) * args.batch,
        "device": str(device),
        "gpu": torch.cuda.get_device_name() if device.type == "cuda" else None,
        "training_seconds": train_seconds,
        "postcheck_n": args.check_n,
        "postcheck": valid,
        "torch": str(torch.__version__),
        "history": history,
        **result,
    }
    for f in archives.values():
        f.close()
    (root / "result.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    log("complete", **{k: v for k, v in report.items() if k not in ("history", "search")})


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--folder", type=Path, default=Path.cwd())
    parser.add_argument("--local", action="store_true")
    parser.add_argument("--device", choices=["cpu", "cuda"], default="cuda")
    parser.add_argument("--batch", type=int, default=2)
    parser.add_argument("--steps", type=int, default=64)
    parser.add_argument("--search-n", type=int, default=16)
    parser.add_argument("--max-seconds", type=int, default=600)
    parser.add_argument("--no-distill", action="store_true")
    parser.add_argument("--no-project", action="store_true")
    parser.add_argument("--fixed-topology", action="store_true")
    parser.add_argument("--check-n", type=int, default=32)
    train(parser.parse_args())


if __name__ == "__main__":
    main()
