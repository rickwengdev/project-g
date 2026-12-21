"""Additional equal-mask controls. Never modify already downloaded primary outputs."""

from __future__ import annotations

import os

os.environ["OPENBLAS_NUM_THREADS"] = "2"
os.environ["MKL_NUM_THREADS"] = "2"
os.environ["OMP_NUM_THREADS"] = "2"

import gc
import hashlib
import json
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile

import analytic_op as op
import benchmark_data as data
import numpy as np
import repair
import run_remote as main
import semantic
import sidecar
import torch
import worker

ARMS = (
    "original",
    "analytic",
    "udfc",
    "directed",
    "half",
    "naive_half",
    "quadratic_half",
)


@torch.no_grad()
def measure(model, k, params, images, y):
    kind = op.family(k)
    tail = op.tail(model, kind)
    matrix = op.matrix(model, kind)
    records = []
    for i, t in enumerate(images.split(48)):
        h, r = op.prefix(model, kind, repair.normalize(t.cuda()))
        base = tail(h @ matrix, r)
        target = torch.as_tensor(y[i * 48 : i * 48 + len(t)], device="cuda")
        z = h[:, :, params["analytic"][0]]
        row = []
        for a in ARMS:
            scores = base if a == "original" else tail(z @ params[a][1], r)
            row.append(
                torch.stack(
                    (
                        scores.argmax(1) == target,
                        repair.center(scores - base).square().mean(1),
                    ),
                    1,
                )
            )
        records.append(torch.stack(row, 1).cpu())
    v = torch.cat(records).numpy()
    if not np.isfinite(v).all():
        raise ValueError("Non-finite case")
    return v


def run():
    keys = list(data.SOURCES["weights"])
    info = {
        "models": {},
        "files": {},
        "worker": worker.digest(__file__),
        "solver": worker.digest("semantic.py"),
        "arms": ARMS,
    }
    bank = {}
    for k in keys:
        model = main.encoder(k)
        kind = op.family(k)
        W = op.matrix(model, kind).cpu().double().numpy()
        original, _ = sidecar.params(model, k)
        more = semantic.augment(model, kind, op.parts(model, kind), W, original)
        bank[k] = {**more, "udfc": original["udfc"], "analytic": original["analytic"]}
        info["models"][k] = main.fingerprint(bank[k])
        del model, original, more
        gc.collect()
        torch.cuda.empty_cache()
    # Open only after every selected matrix is fixed.
    ref = json.loads(Path("extra.json").read_text())
    original = json.loads(Path("manifest.json").read_text())
    info["prior"] = worker.digest("extra.zip")
    for k in keys:
        for a in ("analytic", "udfc"):
            if info["models"][k][a] != ref["models"][k]["weights"][a]:
                raise ValueError("Common weights drifted")
    for domain, spec in original["data"].items():
        with np.load(domain + "_metadata.npz") as meta:
            labels = meta["labels"]
        x = np.memmap(
            domain + ".rgb",
            mode="c",
            dtype=np.uint8,
            shape=(data.N[domain], 224, 224, 3),
        )[: len(labels)]
        if (
            hashlib.sha256(b"".join(hashlib.sha256(p).digest() for p in x)).hexdigest()
            != spec["pixel_digest"]
        ):
            raise ValueError("Unexpected images")
        images = torch.from_numpy(x)
        for k in keys:
            worker.log("directed", model=k, domain=domain)
            model = main.encoder(k)
            p = op.tensors(bank[k], "cuda")
            op.verify(model, k, p, repair.normalize(images[:4].cuda()))
            v = measure(model, k, p, images, labels)
            hits = v[:, :, 0].astype(np.uint8)
            with np.load(ref["scores"][domain + "/" + k]) as z:
                for name in ("original", "analytic", "udfc"):
                    np.testing.assert_array_equal(
                        hits[:, ARMS.index(name)], z["top1"][:, ref["arms"].index(name)]
                    )
            name = "direction_" + domain + "_" + k + ".npz"
            np.savez(name, top1=hits, mse=v[:, :, 1])
            info["files"][name] = worker.digest(name)
            with ZipFile("direction.part", "w", ZIP_DEFLATED) as z:
                z.writestr("record.json", json.dumps(info, allow_nan=False, indent=2))
                for f in info["files"]:
                    z.write(f)
            Path("direction.part").replace("direction.zip")
            del model, p
            gc.collect()
            torch.cuda.empty_cache()
    worker.log("complete", conditions=len(info["files"]))


if __name__ == "__main__":
    with ZipFile("direction.zip", "w") as archive:
        archive.writestr("pending", "Projection under way")
    run()
