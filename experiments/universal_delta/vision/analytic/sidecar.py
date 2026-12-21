"""Independent companion evaluations using exactly the parent benchmark pixels."""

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
import controls
import numpy as np
import repair
import run_remote as study
import torch
import worker

ARMS = (
    "original",
    "neighbor",
    "udfc",
    "udfc_ridge",
    "linear",
    "quadratic",
    "analytic",
    "mean",
    "joint",
    "uncertain",
)


def params(model, key):
    kind = op.family(key)
    F, mu, scale, activation, pool = op.parts(model, kind)
    W = op.matrix(model, kind).cpu().double().numpy()
    extras = {}
    if kind != "convnext":
        norm = model.layer4[-1].bn2 if kind == "resnet" else model.features[-1][1]
        extras = {
            "mean_in": norm.running_mean.cpu().double().numpy(),
            "var_in": norm.running_var.cpu().double().numpy(),
            "epsilon": norm.eps,
        }
    return controls.fit(F, mu, scale, activation, pool, W, **extras)


@torch.no_grad()
def measure(model, key, mapping, images, y):
    batches = []
    kind = op.family(key)
    end = op.tail(model, kind)
    W = op.matrix(model, kind)
    for j, t in enumerate(images.split(48)):
        x = repair.normalize(t.cuda())
        target = torch.as_tensor(y[48 * j : 48 * j + len(x)], device="cuda")
        z, skip = op.prefix(model, kind, x)
        kept = z[:, :, mapping["analytic"][0]]
        base = end(z @ W, skip)
        record = []
        for method in ARMS:
            logit = (
                base if method == "original" else end(kept @ mapping[method][1], skip)
            )
            record.append(
                torch.stack(
                    (
                        logit.argmax(1) == target,
                        repair.center(logit - base).square().mean(1),
                    ),
                    1,
                )
            )
        batches.append(torch.stack(record, 1).cpu())
    return torch.cat(batches).numpy()


def main():
    frozen = {}
    record = {
        "worker": worker.digest(__file__),
        "engine": worker.digest("controls.py"),
        "models": {},
        "arms": ARMS,
        "scores": {},
    }
    keys = list(data.SOURCES["weights"])
    # No evaluation archive is opened until every coefficient is fixed.
    for k in keys:
        model = study.encoder(k)
        params_k, info = params(model, k)
        if set(params_k) != set(ARMS[1:]) or not all(
            np.array_equal(ix, params_k["analytic"][0]) for ix, _ in params_k.values()
        ):
            raise ValueError("Distinct removal masks")
        record["models"][k] = {"control": info, "weights": study.fingerprint(params_k)}
        frozen[k] = params_k
        del model
        gc.collect()
        torch.cuda.empty_cache()
    parent = json.loads(Path("manifest.json").read_text())
    record["primary"] = worker.digest("trial.zip")
    payload = []

    def checkpoint():
        record["files"] = {n: worker.digest(n) for n in payload}
        Path("extra.json").write_text(
            json.dumps(record, allow_nan=False, indent=2) + "\n"
        )
        with ZipFile("extra.part", "w", ZIP_DEFLATED) as z:
            for p in ["extra.json", *payload]:
                z.write(p)
        Path("extra.part").replace("extra.zip")

    for k in keys:
        for a in ("linear", "analytic"):
            if parent["models"][k]["pure"][a] != record["models"][k]["weights"][a]:
                raise ValueError("Different shared projections")
    for domain, spec in parent["data"].items():
        with np.load(domain + "_metadata.npz") as z:
            labels = z["labels"]
        raw = np.memmap(
            domain + ".rgb",
            mode="c",
            dtype=np.uint8,
            shape=(data.N[domain], 224, 224, 3),
        )[: len(labels)]
        pin = hashlib.sha256(
            b"".join(hashlib.sha256(r).digest() for r in raw)
        ).hexdigest()
        if pin != spec["pixel_digest"]:
            raise ValueError("Image drift")
        images = torch.from_numpy(raw)
        for k in keys:
            worker.log("controls", model=k, domain=domain)
            model = study.encoder(k)
            mapping = op.tensors(frozen[k], "cuda")
            info = op.verify(model, k, mapping, repair.normalize(images[:4].cuda()))
            record["models"][k]["physical"] = info
            seen = measure(model, k, mapping, images, labels)
            if not np.isfinite(seen).all():
                raise ArithmeticError("Non-finite results")
            hits = seen[:, :, 0].astype(np.uint8)
            with np.load(parent["scores"][domain + "/" + k]["evidence"]) as z:
                old = z["flags"]
                for a in ("original", "linear", "analytic"):
                    np.testing.assert_array_equal(
                        old[:, parent["arms"].index(a), 0], hits[:, ARMS.index(a)]
                    )
            name = "extra_" + domain + "_" + k + ".npz"
            np.savez(name, top1=hits, mse=seen[:, :, 1])
            payload.append(name)
            record["scores"][domain + "/" + k] = name
            del model, mapping
            gc.collect()
            torch.cuda.empty_cache()
            checkpoint()
    worker.log("control_complete", count=len(payload))


if __name__ == "__main__":
    main()
