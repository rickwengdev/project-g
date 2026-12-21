"""Test controlled operator repairs without transmitting any images or original weights."""

from __future__ import annotations

import os

os.environ["OPENBLAS_NUM_THREADS"] = "2"
os.environ["MKL_NUM_THREADS"] = "2"
os.environ["OMP_NUM_THREADS"] = "2"

import gc
import hashlib
import json
import sys
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile

import analytic_op as op
import benchmark_data as sources
import numpy as np
import repair
import torch
import torchvision
import worker
from torchvision import models

ALL_DATASETS = ("threshold", "r", "sketch")
torch.set_num_threads(2)


def fingerprint(mapping):
    return {
        k: hashlib.sha256(
            ix.astype("<i8").tobytes() + w.astype("<f4").tobytes()
        ).hexdigest()
        for k, (ix, w) in mapping.items()
    }


def encoder(k):
    src = sources.SOURCES["weights"][k]
    if not src[0].startswith("https://download.pytorch.org/models/"):
        raise ValueError(k)
    f = worker.get(Path(src[0]).name, *src)
    net = models.get_model(k, weights=None)
    net.load_state_dict(
        torch.load(f, map_location="cpu", weights_only=True), strict=True
    )
    return net.requires_grad_(False).eval().cuda()


@torch.no_grad()
def calibrate(model, key, examples, proof):
    kind = op.family(key)
    estimates = op.weight_only(model, key)
    pure, _ = estimates
    if fingerprint(pure) != proof:
        raise ValueError("Non-reproducible image-free transformation")
    seed = pure["naive"][0]
    moment = None
    initial = None
    total = 0
    for j in range(3):
        block = None
        count = 0
        for image in examples[:768].split(32):
            x = repair.views(repair.normalize(image.cuda()))[j]
            h, _ = op.prefix(model, kind, x)
            z = h.flatten(0, 1).double()
            if block is None:
                block = z.T @ z
            else:
                block.addmm_(z.T, z)
            count += len(z)
        if j == 0:
            initial = block.cpu().numpy() / count
        moment = block if moment is None else moment + block
        total += count
    params = op.baseline(
        model, key, moment.cpu().numpy() / total, estimates, seed, clean=initial
    )
    if fingerprint({k: params[k] for k in op.PURE}) != proof:
        raise ArithmeticError("Calibration modified image-free update")
    if set(params) != set(op.ARMS) - {"original"}:
        raise ValueError("Incomplete ablations")
    data = op.tensors(params, "cuda")
    checks = op.verify(model, key, data, repair.normalize(examples[:6].cuda()))
    return params, checks


@torch.no_grad()
def measure(model, key, params, images, targets, classes):
    # Cache only the unchanged prefix per batch, then run the exact narrower tail.
    kind = op.family(key)
    tail = op.tail(model, kind)
    data = op.tensors(params, "cuda")
    W = op.matrix(model, kind)
    partial = torch.as_tensor(classes, dtype=torch.long, device="cuda")
    scores = []
    for j, image in enumerate(images.split(48)):
        if j % 300 == 0:
            worker.log("score_progress", model=key, position=j * 48, of=len(images))
        x = repair.normalize(image.cuda())
        h, skip = op.prefix(model, kind, x)
        y = torch.as_tensor(targets[j * 48 : j * 48 + len(x)], device="cuda")
        direct = tail(h @ W, skip)
        leader = direct.argmax(1)
        batch = []
        hidden = {}
        for a in op.ARMS:
            if a == "original":
                z = direct
            else:
                indices, w = data[a]
                group = (
                    "obs"
                    if a.startswith("obs")
                    else "energy"
                    if a.startswith("energy")
                    else "scale"
                )
                if group not in hidden:
                    hidden[group] = h[:, :, indices]
                z = tail(hidden[group] @ w, skip)
            pred = z.argmax(1)
            top5 = (z.topk(5, 1).indices == y[:, None]).any(1)
            restricted = (
                pred if len(classes) == 1000 else partial[z[:, partial].argmax(1)]
            )
            diff = repair.center(z - direct)
            batch.append(
                torch.stack(
                    (
                        pred == y,
                        top5,
                        pred == leader,
                        restricted == y,
                        diff.square().mean(1),
                    ),
                    1,
                )
            )
        scores.append(torch.stack(batch, 1).cpu())
    values = torch.cat(scores).numpy()
    if not np.isfinite(values).all() or values.shape != (len(targets), len(op.ARMS), 5):
        raise ArithmeticError("Invalid outputs")
    return values


def main():
    keys = list(sources.SOURCES["weights"])
    datasets = sys.argv[1:] or ALL_DATASETS
    if (
        not set(datasets) <= set(ALL_DATASETS)
        or not torch.cuda.is_available()
        or torch.backends.cudnn.allow_tf32
        or torch.backends.cuda.matmul.allow_tf32
    ):
        raise ValueError("Unexpected study")
    info = {
        "torch": str(torch.__version__),
        "torchvision": str(torchvision.__version__),
        "gpu": torch.cuda.get_device_name(),
        "worker": worker.digest(__file__),
        "sources": worker.digest("analytic.json"),
        "arms": op.ARMS,
        "metrics": ["accuracy", "top5", "agreement", "restricted", "logit_mse"],
        "models": {},
        "data": {},
        "scores": {},
    }
    # Compute and commit all purely analytic solutions before acquiring any images.
    for k in keys:
        worker.log("weight_only", model=k)
        model = encoder(k)
        simple, _ = op.weight_only(model, k)
        info["models"][k] = {
            "file": sources.SOURCES["weights"][k][2],
            "pure": fingerprint(simple),
        }
        del simple, model
        gc.collect()
        torch.cuda.empty_cache()
    original = hashlib.sha256(
        json.dumps(info["models"], sort_keys=True).encode()
    ).hexdigest()
    worker.log("analytic_frozen", sha=original)
    info["weight_only_digest"] = original
    calibration, tokens = sources.reference()
    info["calibration"] = hashlib.sha256(b"".join(tokens)).hexdigest()
    frozen = {}
    for k in keys:
        worker.log("calibrate", model=k)
        model = encoder(k)
        params, checks = calibrate(model, k, calibration, info["models"][k]["pure"])
        frozen[k] = params
        info["models"][k].update(conditions=fingerprint(params), physical=checks)
        worker.log(
            "verified",
            model=k,
            physical=len(checks),
            max_error=max(t["max_error"] for t in checks.values()),
        )
        del model
        gc.collect()
        torch.cuda.empty_cache()
    payload = []
    all_pins = {}

    def checkpoint():
        info["files"] = {s: worker.digest(s) for s in payload}
        Path("manifest.json").write_text(
            json.dumps(info, ensure_ascii=True, allow_nan=False, indent=2) + "\n"
        )
        with ZipFile("trial.part", "w", ZIP_DEFLATED) as z:
            for file in [*payload, "manifest.json"]:
                z.write(file)
        Path("trial.part").replace("trial.zip")

    checkpoint()
    for domain in datasets:
        worker.log("begin", domain=domain)
        exclude = None
        if domain == "threshold":
            exclude = sources.dataset("matched", tokens)
            info["old_pixels"] = hashlib.sha256(b"".join(exclude)).hexdigest()
        images, labels, pins, details = sources.dataset(domain, tokens, exclude)
        details["cross_panel"] = {
            d: len(set(pins) & other) for d, other in all_pins.items()
        }
        all_pins[domain] = set(pins)
        info["data"][domain] = details
        # Only digests of processed pixels are retained for duplicate auditing.
        name = domain + "_metadata.npz"
        np.savez(
            name,
            labels=labels,
            ids=np.frombuffer(b"".join(pins), dtype=np.uint8).reshape(-1, 32),
        )
        payload.append(name)
        for k in keys:
            worker.log("evaluate", domain=domain, model=k)
            model = encoder(k)
            evidence = op.verify(
                model,
                k,
                op.tensors(frozen[k], "cuda"),
                repair.normalize(images[:4].cuda()),
            )
            values = measure(
                model,
                k,
                frozen[k],
                images,
                labels,
                np.unique(labels) if domain == "r" else np.arange(1000),
            )
            name = domain + "_" + k + ".npz"
            np.savez(
                name, flags=values[:, :, :4].astype(np.uint8), errors=values[:, :, 4]
            )
            payload.append(name)
            info["scores"][domain + "/" + k] = {
                "images": len(images),
                "evidence": name,
                "max_gap": max(z["max_error"] for z in evidence.values()),
            }
            del model, values
            gc.collect()
            torch.cuda.empty_cache()
            checkpoint()
            worker.log("scored", domain=domain, model=k, images=len(images))
        del images
        gc.collect()
    worker.log("complete", conditions=len(info["scores"]))


if __name__ == "__main__":
    main()
