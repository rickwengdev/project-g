"""Public STL10 image input, then ImageNet-V2 evaluation. Run in a fresh worker."""

from __future__ import annotations

import gc
import hashlib
import json
import sys
import tarfile
from io import BytesIO
from pathlib import Path, PurePosixPath
from zipfile import ZIP_STORED, ZipFile

import evaluation
import numpy as np
import pyarrow.parquet as pq
import repair
import surgery
import torch
import torchvision
import worker
from PIL import Image
from torchvision import models

CONFIG = json.loads(Path("internal.json").read_text())
PLAN = json.loads(Path("plan.json").read_text())
torch.set_num_threads(2)


def rgb(raw):
    with Image.open(BytesIO(raw)) as im:
        w, h = im.size
        if max(w, h) > 15000 or min(w, h) < 2:
            raise ValueError("Unexpected dimensions")
        s = 256 / min(w, h)
        a, b = max(256, round(s * w)), max(256, round(s * h))
        if max(a, b) > 12000:
            raise ValueError("Unbounded aspect ratio")
        x, y = (a - 224) // 2, (b - 224) // 2
        img = im.convert("RGB").resize((a, b), Image.Resampling.BILINEAR)
        return np.array(img.crop((x, y, x + 224, y + 224)), dtype=np.uint8)


def calibration():
    table = pq.read_table(
        worker.get("train.parquet", *CONFIG["stl"]), columns=["image"]
    )
    if len(table) != 5000:
        raise ValueError("STL10 train drift")
    order = np.random.default_rng(PLAN["seed"]).permutation(len(table))[:1024]
    imgs = table["image"].take(order).to_pylist()
    x = np.stack([rgb(t["bytes"]) for t in imgs])
    return torch.from_numpy(x), [hashlib.sha256(a).digest() for a in x]


def test(hashes):
    src = worker.get("matched.tar", *CONFIG["v2"])
    x = np.memmap("matched.rgb", mode="w+", shape=(10000, 224, 224, 3), dtype=np.uint8)
    labels, ids, files = [], [], set()
    calibration_pixels = set(hashes)
    with tarfile.open(src, mode="r:*") as z:
        for item in z:
            p = PurePosixPath(item.name)
            if (
                not item.isfile()
                or p.suffix.lower() not in (".jpg", ".jpeg", ".png")
                or p.name.startswith(".")
            ):
                continue
            if (
                not p.parent.name.isdigit()
                or not 0 < item.size < 25_000_000
                or p in files
            ):
                raise ValueError("Unexpected image member")
            files.add(p)
            # Never extract paths from the archive to disk.
            with z.extractfile(item) as f:
                a = rgb(f.read())
            x[len(labels)] = a
            labels.append(int(p.parent.name))
            ids.append(hashlib.sha256(a).digest())
            if len(labels) % 2500 == 0:
                worker.log("images", count=len(labels))
    x.flush()
    y = np.array(labels, dtype=np.int64)
    if (
        len(y) != 10000
        or min(y) != 0
        or max(y) != 999
        or not np.all(np.bincount(y) == 10)
    ):
        raise ValueError("Test ontology drift")
    repeated = np.array([a in calibration_pixels for a in ids])
    return (
        torch.from_numpy(x),
        torch.from_numpy(y),
        repeated,
        hashlib.sha256(b"".join(ids)).hexdigest(),
    )


def encoder(k):
    enum, version, file, _ = CONFIG["weights"][k]
    entry = getattr(getattr(models, enum), version)
    if entry.url != "https://download.pytorch.org/models/" + file:
        raise ValueError("Weight source changed")
    path = worker.get(file, entry.url, 0, CONFIG["pins"][k])
    model = models.get_model(k, weights=None)
    model.load_state_dict(
        torch.load(path, map_location="cpu", weights_only=True), strict=True
    )
    return model.eval().requires_grad_(False).cuda()


def main():
    if (
        not torch.cuda.is_available()
        or torch.backends.cuda.matmul.allow_tf32
        or torch.backends.cudnn.allow_tf32
    ):
        raise RuntimeError("Expected FP32 CUDA")
    keys = sys.argv[1:] or list(surgery.NETS)
    if not set(keys) <= set(surgery.NETS):
        raise ValueError("Unknown encoder")
    calibrate, hashes = calibration()
    frozen = {}
    # All weights and step choices fixed before any test images are read.
    for k in keys:
        worker.log("prepare", key=k)
        m = encoder(k)
        ids, params, details = repair.recover(m, k, calibrate, rank=PLAN["rank"])
        proof = evaluation.verify(
            m, k, ids, params, repair.normalize(calibrate[:8].cuda())
        )
        frozen[k] = (ids.cpu(), {a: w.cpu() for a, w in params.items()}, details, proof)
        worker.log(
            "fitted",
            key=k,
            width=len(ids),
            error=max(b["error"] for b in proof.values()),
        )
        del m, ids, params
        gc.collect()
        torch.cuda.empty_cache()
    x, y, repeat, pin = test(hashes)
    worker.log("test_ready", frames=len(y), overlap=int(repeat.sum()))
    receipt = {
        "models": {},
        "test": pin,
        "dataset": worker.digest("matched.tar"),
        "calibration": hashlib.sha256(b"".join(hashes)).hexdigest(),
        "gpu": torch.cuda.get_device_name(),
        "torch": str(torch.__version__),
        "vision": str(torchvision.__version__),
        "worker": worker.digest(__file__),
        "plan": worker.digest("plan.json"),
        "sources": worker.digest("internal.json"),
        "arms": repair.ARMS,
        "metrics": evaluation.METRICS,
        "repeated": int(repeat.sum()),
        "files": {},
    }

    def publish():
        receipt["files"] = {name: worker.digest(name) for name in names}
        Path("receipt.json").write_text(json.dumps(receipt, indent=2, allow_nan=False))
        with ZipFile("internal.zip", "w", ZIP_STORED) as dest:
            for file in [*names, "receipt.json"]:
                dest.write(file)

    names = []
    for k in keys:
        ids, params, details, proof = frozen[k]
        m = encoder(k)
        active = {a: w.cuda() for a, w in params.items()}
        actual = evaluation.verify(
            m, k, ids.cuda(), active, repair.normalize(x[:8].cuda())
        )
        if any(v["weight"] != proof[a]["weight"] for a, v in actual.items()):
            raise ArithmeticError("Model changed")
        outcomes = evaluation.score(m, k, ids.cuda(), active, x, y)
        path = k + ".npz"
        np.savez_compressed(
            path,
            scores=outcomes,
            repeat=repeat,
            indices=ids.numpy(),
            **{
                a: params[a].numpy() for a in ("ols", "white_bound", "white_bound_mean")
            },
        )
        names.append(path)
        receipt["models"][k] = {
            "sha256": CONFIG["pins"][k],
            "fit": details,
            "physical": actual,
            "calibration_physical": proof,
        }
        publish()
        worker.log(
            "scored",
            key=k,
            images=len(x),
            original_top1=float(outcomes[:, 0, 0].mean()),
        )
        del m, active
        gc.collect()
        torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
