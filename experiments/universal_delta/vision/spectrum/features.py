"""One offline pass, no labels or downloaded data used for neural optimization."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
import remote
import repair
import surgery
import torch
import worker

KEY = "mobilenet_v3_large"


def mixture():
    cfg = json.loads(Path("diverse.json").read_text())
    images = []
    for j, k in enumerate(("stl", "pets", "dtd", "resisc")):
        rows = pq.read_table(
            worker.get(k + ".parquet", *cfg[k]["files"]["train"]), columns=["image"]
        )
        order = np.random.default_rng(57801 + j).permutation(len(rows))[:256]
        x = np.stack(
            [remote.rgb(p["bytes"]) for p in rows["image"].take(order).to_pylist()]
        )
        images.append(x)
        worker.log("calibration", source=k)
    # Balanced domain order within fit, rate and witness blocks.
    u = np.stack(images, axis=1).reshape(-1, 224, 224, 3)
    return torch.from_numpy(u), [hashlib.sha256(a).digest() for a in u]


@torch.no_grad()
def run():
    model = remote.encoder(KEY)
    original, h0 = remote.calibration()
    varied, h1 = mixture()
    bn = model.features[-1][1]
    arrays = {
        "in_weight": model.features[-1][0].weight[:, :, 0, 0].cpu().numpy(),
        "scale": bn.weight.cpu().numpy(),
        "bn_bias": bn.bias.cpu().numpy(),
        "bn_mean": bn.running_mean.cpu().numpy(),
        "bn_var": bn.running_var.cpu().numpy(),
        "epsilon": np.array(bn.eps),
    }
    for name, index in (("hidden", 0), ("class", 3)):
        layer = model.classifier[index]
        arrays[name + "_w"] = layer.weight.T.contiguous().cpu().numpy()
        arrays[name + "_b"] = layer.bias.cpu().numpy()
    for name, images in [("stl", original), ("mix", varied)]:
        views = repair.collect(model, KEY, images, "cuda")
        arrays[name] = np.stack([a[:, 0].cpu().numpy() for a, _ in views])
        if len(views) != 3:
            raise ValueError("Missing view")
    np.savez_compressed("calibration.npz", **arrays)
    x, y, dup, pin = remote.test(h0 + h1)
    values = []
    labels = []
    for b in x.split(48):
        h = repair.normalize(b.cuda())
        a, _ = surgery.prefix(model, KEY, h)
        values.append(a[:, 0].cpu())
        labels.append(model.classifier(a[:, 0]).argmax(1).cpu())
    np.savez_compressed(
        "validation.npz",
        z=torch.cat(values).numpy(),
        y=y.numpy(),
        reference=torch.cat(labels).numpy(),
        duplicate=dup,
    )
    note = {
        "calibration": worker.digest("calibration.npz"),
        "test": worker.digest("validation.npz"),
        "test_images": pin,
        "stl_images": hashlib.sha256(b"".join(h0)).hexdigest(),
        "mix_images": hashlib.sha256(b"".join(h1)).hexdigest(),
        "overlap": int(dup.sum()),
        "repeated_calibration": int(len(h1) - len(set(h1))),
        "worker": worker.digest(__file__),
        "model": remote.CONFIG["pins"][KEY],
        "source": worker.digest("diverse.json"),
    }
    Path("feature.json").write_text(json.dumps(note, indent=2) + "\n")
    worker.log("complete", overlap=int(dup.sum()), count=len(x))


if __name__ == "__main__":
    run()
