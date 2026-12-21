"""Colab: pre-trained public image encoders only. No correction or selection on the GPU."""

from __future__ import annotations

import gc
import hashlib
import json
import subprocess
import sys
from io import BytesIO
from pathlib import Path
from time import monotonic

import numpy as np
import pyarrow.parquet as pq
import torch
import torch.nn.functional as F
import torchvision
from PIL import Image
from torchvision import models

START = monotonic()
torch.set_num_threads(2)
torch.backends.cuda.matmul.allow_tf32 = False
torch.backends.cudnn.allow_tf32 = False
torch.manual_seed(1989)


def log(phase, **kw):
    print(
        json.dumps(
            {"phase": phase, "time": round(monotonic() - START, 2), **kw},
            allow_nan=False,
        ),
        flush=True,
    )


def digest(p):
    with Path(p).open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def get(p, url, size, sha):
    path = Path(p)
    if not path.exists():
        subprocess.run(
            [
                "curl",
                "-fsSL",
                "--proto",
                "=https",
                "--proto-redir",
                "=https",
                "--retry",
                "3",
                "--retry-max-time",
                "200",
                "--connect-timeout",
                "18",
                "--max-time",
                "300",
                "--max-filesize",
                str(size or 500_000_000),
                url,
                "-o",
                str(path),
            ],
            timeout=560,
            check=True,
        )
    if (size and path.stat().st_size != size) or not digest(path).startswith(sha):
        raise ValueError("Source drift " + str(path))
    return path


def pixels(x):
    img = Image.open(BytesIO(x["bytes"]))
    if img.size != (32, 32):
        raise ValueError("Image dimensions changed")
    return np.asarray(img.convert("RGB"), dtype=np.uint8)


def read_data(files, dataset):
    classes = 10 if dataset == "c10" else 100
    label = "label" if classes == 10 else "fine_label"
    source = pq.read_table(
        get(dataset + "train.parquet", *files[dataset + "train"]),
        columns=["img", label],
    )
    test = pq.read_table(
        get(dataset + "test.parquet", *files[dataset + "test"]), columns=["img", label]
    )
    if len(source) != 50000 or len(test) != 10000:
        raise ValueError("Unexpected observation count")
    # Reserve a fixed random unlabelled subset before looking at any training labels.
    rng = np.random.default_rng(9464 + classes)
    perm = rng.permutation(len(source))
    query = perm[:4096]
    train = perm[4096:]
    labels = source[label].to_numpy()
    selected = np.stack(
        [train[labels[train] == k][:100] for k in range(classes)]
    ).T.reshape(-1)
    out = {}
    x = []

    def add(key, images, targets):
        if targets is not None:
            out[key] = np.asarray(targets, dtype=np.int64)
        x.append(images)

    data = np.stack(
        [pixels(v) for v in source["img"].take(np.r_[selected, query]).to_pylist()]
    )
    add("train", data[: len(selected)], labels[selected])
    add("query", data[len(selected) :], None)
    if len(set(selected) & set(query)):
        raise ValueError("Overlap with labelled inputs")
    add(
        "test",
        np.stack([pixels(v) for v in test["img"].to_pylist()]),
        test[label].to_numpy(),
    )
    if classes == 10:
        path = get("v6img.npy", *files["v6images"])
        label_path = get("v6lab.npy", *files["v6labels"])
        add(
            "test101",
            np.load(path, allow_pickle=False),
            np.load(label_path, allow_pickle=False),
        )
    out["source_ids"] = selected
    out["query_ids"] = query
    out["counts"] = np.array(list(map(len, x)))
    images = np.concatenate(x)
    fingerprints = [[hashlib.sha256(img).digest() for img in part] for part in x]
    # For sensitivity exclude evaluation pixels identical to either
    # calibration or labelled feature-extraction sources.
    forbidden = set(fingerprints[0]) | set(fingerprints[1])
    out["test_repeat"] = np.asarray([h in forbidden for h in fingerprints[2]])
    if classes == 10:
        out["test101_repeat"] = np.asarray([h in forbidden for h in fingerprints[3]])
    seen = set()
    duplicates = []
    for sub in fingerprints:
        duplicates.append(sum(h in seen for h in sub))
        seen.update(sub)
    out["duplicate_pixels_prev"] = np.asarray(duplicates)
    out["pixel_sha"] = np.array(hashlib.sha256(images).hexdigest())
    log("dataset", name=dataset, n=len(images), duplicates=duplicates)
    return torch.from_numpy(images), out


def backbone(key, spec):
    enum, version, file, width = spec
    src = getattr(getattr(models, enum), version)
    if src.url != "https://download.pytorch.org/models/" + file:
        raise ValueError("Unexpected torch weight URL")
    pin = file.split("-")[-1].split(".")[0]
    dst = get(file, src.url, 0, pin)
    model = models.get_model(key, weights=None)
    data = torch.load(dst, map_location="cpu", weights_only=True)
    model.load_state_dict(data, strict=True)
    if key == "resnet50":
        model.fc = torch.nn.Identity()
    elif key == "vit_b_16":
        model.heads = torch.nn.Identity()
    else:
        model.classifier[-1] = torch.nn.Identity()
    return model.eval().requires_grad_(False).to("cuda"), digest(dst), width


@torch.no_grad()
def extract(k, model, x, width):
    mu = torch.tensor([0.485, 0.456, 0.406], device="cuda")[None, :, None, None]
    sigma = torch.tensor([0.229, 0.224, 0.225], device="cuda")[None, :, None, None]
    z = []
    for i, b in enumerate(x.split(96)):
        a = b.to("cuda", non_blocking=True).permute(0, 3, 1, 2).float().div_(255.0)
        a = F.interpolate(a, size=(224, 224), mode="bilinear", align_corners=False)
        a = (a - mu) / sigma
        # Mixed-precision features are shared by every competing head.
        with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
            v = model(a)
        if v.shape != (len(b), width):
            raise ArithmeticError((k, v.shape))
        z.append(v.half().cpu())
        if i % 75 == 0:
            log("inference", key=k, frames=min((i + 1) * 96, len(x)))
    out = torch.cat(z).numpy()
    if not np.isfinite(out).all():
        raise ArithmeticError("Non-finite features")
    return out


def run(dataset):
    cfg = json.loads(Path("sources.json").read_text())
    spec = json.loads(Path("options.json").read_text())
    if (
        dataset not in ("c10", "c100")
        or not torch.cuda.is_available()
        or not torch.cuda.is_bf16_supported()
    ):
        raise RuntimeError("Unsupported execution")
    meta = {
        "gpu": torch.cuda.get_device_name(),
        "torch": str(torch.__version__),
        "torchvision": str(torchvision.__version__),
        "config": digest("sources.json"),
        "worker": digest(__file__),
        "dataset": dataset,
        "models": {},
    }
    log("start", gpu=meta["gpu"], torch=meta["torch"], vision=meta["torchvision"])
    images, part = read_data(cfg["files"], dataset)
    np.savez("labels.npz", **part)
    meta["labels"] = digest("labels.npz")
    for key in spec["models"]:
        log("load", key=key)
        model, pin, width = backbone(key, cfg["weights"][key])
        features = extract(key, model, images, width)
        np.savez_compressed(key + ".npz", features=features)
        meta["models"][key] = {
            "pretrained": pin,
            "sha256": digest(key + ".npz"),
            "width": width,
            "frames": len(images),
            "cumulative": monotonic() - START,
        }
        Path("receipt.json").write_text(
            json.dumps(meta, allow_nan=False, indent=2) + "\n"
        )
        log("saved", model=key, n=len(images), size=Path(key + ".npz").stat().st_size)
        del model, features
        gc.collect()
        torch.cuda.empty_cache()
    log("complete", models=list(meta["models"]))


if __name__ == "__main__":
    run(sys.argv[1])
