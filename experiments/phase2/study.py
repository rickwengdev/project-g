"""One paired seed per worker, atomic per-run checkpoints, no test-driven stopping."""

import argparse
import hashlib
import json
import time

import numpy as np
import torch
from torch.nn import functional as F

from .data import CACHE, HERE, MODES, PROTOCOL, SEEDS, SOURCES, TASKS
from .model import classifier


def file_name(name, seed, mode, width):
    return CACHE / "trials" / f"{name}_{seed}_{mode}_{width}.json"


def schedule():
    for name in TASKS:
        for mode in MODES:
            yield name, mode, PROTOCOL["width"]
    panel = PROTOCOL["scale_check"]
    for name in panel["tasks"]:
        for width in panel["widths"]:
            for mode in panel["modes"]:
                yield name, mode, width


def trial(name, seed, mode, width):
    torch.manual_seed(seed)
    with np.load(CACHE / (name + ".npz")) as f:
        if str(f["source"]) != SOURCES[name]:
            raise ValueError("Wrong archive")
        x, y, xt, yt = [torch.from_numpy(f[k]) for k in ("x", "y", "xt", "yt")]
    classes = int(y.max()) + 1
    net = classifier(x.shape[1:-1], x.shape[-1], classes, mode, width)
    opt = torch.optim.AdamW(net.parameters(), lr=0.003, weight_decay=0.01)
    epochs = PROTOCOL["epochs"]
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(opt, epochs, eta_min=0.0003)
    gen = torch.Generator().manual_seed(seed)
    start = time.perf_counter()
    for _ in range(epochs):
        for idx in torch.randperm(len(y), generator=gen).split(PROTOCOL["batch_size"]):
            opt.zero_grad(set_to_none=True)
            loss = F.cross_entropy(net(x[idx]), y[idx])
            loss.backward()
            opt.step()
        scheduler.step()
    seconds = time.perf_counter() - start
    net.eval()
    with torch.inference_mode():
        scores = torch.cat([net(z) for z in xt.split(64)])
        if not torch.isfinite(scores).all():
            raise ValueError("non-finite outputs")
        pred = scores.argmax(1)
        record = {
            "dataset": name,
            "seed": seed,
            "mode": mode,
            "width": width,
            "train": len(y),
            "test": len(yt),
            "correct": int((pred == yt).sum()),
            "train_s": round(seconds, 4),
            "parameters": sum(p.numel() for p in net.parameters()),
            "protocol": hashlib.sha256((HERE / "protocol.json").read_bytes()).hexdigest(),
        }
        if mode == "anchored":
            record["beta"] = net.mixer.raw.tanh().tolist()
        path = file_name(name, seed, mode, width)
        if (
            seed == SEEDS[0]
            and name in ("GunPoint", "SyntheticControl")
            and mode in ("anchored", "equal", "attention", "conv", "linear")
        ):
            torch.save(net.state_dict(), path.with_suffix(".pt"))
        np.save(path.with_suffix(".npy"), pred.numpy())
        tmp = path.with_suffix(".tmp")
        tmp.write_text(json.dumps(record) + "\n")
        tmp.replace(path)
    return record


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--seed", type=int, choices=SEEDS, required=True)
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    (CACHE / "trials").mkdir(exist_ok=True)
    for name, mode, width in schedule():
        if args.resume and file_name(name, args.seed, mode, width).is_file():
            continue
        record = trial(name, args.seed, mode, width)
        print(name, mode, width, record["train_s"], flush=True)


if __name__ == "__main__":
    main()
