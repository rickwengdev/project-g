"""Compile readouts before testing. Check operation counts, parameter budget and numerical equivalence."""

import json
import sys

import numpy as np
import onnx
from onnx import numpy_helper as nh

from experiments.budget.study import inspect
from experiments.robust.data import digest

from .common import HERE, OUT, PROJECT, ROOT, ZERO, development, examples, finish, save
from .registry import ADAPTERS, FILES, LOCK, family, fewshot, path, trained, variants


def audit(src, dest):
    a = onnx.load(src)
    b = onnx.load(dest)
    changed = []
    for x, y in zip(a.graph.initializer, b.graph.initializer, strict=True):
        if x != y:
            if (
                x.name != y.name
                or x.dims != y.dims
                or x.data_type != y.data_type
                or not np.isfinite(nh.to_array(y)).all()
            ):
                raise ValueError(x.name)
            changed.append(x.name)
            y.CopyFrom(x)
    if not changed or a.SerializeToString() != b.SerializeToString():
        raise ValueError("Changed graph or empty update")
    return changed


def setup(k, batch):
    a = ADAPTERS[k]
    src = FILES[k]
    key = path(k)
    key.parent.mkdir(exist_ok=True)
    z = trained()["zero"]
    a.compile_model(k, z, key)
    changed = audit(src, key)
    before = inspect(src)
    after = inspect(key)
    for metric in ["total_mac", "matmul_mac", "conv_mac", "conv", "matmul", "nodes"]:
        if before[metric] != after[metric]:
            raise ValueError(metric)
    probe = a.capture(k, True)
    compiled = a.capture(k, True, key)
    samples = []
    maximum = np.zeros(2)
    mismatch = matches = 0
    for _, _, im, (gt, valid) in batch:
        raw = probe(im)
        base = a.replay(k, raw, ZERO)
        samples.append(examples(finish(base), gt, valid))
        y = a.replay(k, raw, z)
        pred = a.replay(k, compiled(im), ZERO)
        if len(pred) != len(y):
            mismatch += 1
        elif len(y):
            diff = np.abs(pred - y)
            maximum = np.maximum(maximum, [diff[:, :4].max(), diff[:, 4].max()])
            matches += len(y)
    if mismatch > 2 or matches == 0 or maximum[0] > 0.1 or maximum[1] > 0.0005:
        raise ValueError((k, mismatch, matches, maximum))
    few = fewshot(np.concatenate(samples), z)
    a.compile_model(k, few, path(k, "few16"))
    audit(src, path(k, "few16"))
    entry = {
        "model": k,
        "architecture": family(k),
        "adapter": a.__name__.split(".")[-1],
        "source": str(src.relative_to(PROJECT)),
        "before": before,
        "after": after,
        "changed": changed,
        "few16": few.tolist(),
        "few_sha": digest(path(k, "few16")),
        "over_24g": before["conv_mac"] > 24_000_000_000,
        "dev": {
            "rows_compared": matches,
            "count_mismatch_images": mismatch,
            "max_abs_xywh": maximum[0],
            "max_abs_score": maximum[1],
        },
    }
    save(ROOT / "prep" / f"{k}.json", entry)
    print(k, before["conv_mac"], matches, mismatch, maximum, flush=True)


def fixed():
    paths = [
        HERE / f
        for f in (
            "protocol.json",
            "common.py",
            "panels.py",
            "registry.py",
            "build.py",
            "fit.py",
            "distance.py",
            "distribution.py",
            "anchors.py",
            "exponential.py",
            "capture.py",
            "evaluate.py",
        )
    ]
    paths += [
        ROOT / "audit_ufdd.json",
        ROOT / "audit_oi.json",
        OUT / "training.json",
        ROOT / "anonymous.npz",
        HERE.parent / "frontier/wider_ap.py",
        HERE.parent / "direction/verify_results.py",
        HERE.parent / "robust/data.py",
        PROJECT / "silicon.py",
        PROJECT / "kernels.cpp",
        PROJECT / "data/direction/annotations.zip",
        PROJECT / "data/direction/images.zip",
    ]
    return {str(p.relative_to(PROJECT)): digest(p) for p in paths}


def seal():
    if LOCK.exists() or (OUT / "blind.json").exists():
        raise ValueError("Already frozen")
    entries = {}
    for k, src in FILES.items():
        e = json.loads((ROOT / "prep" / f"{k}.json").read_text())
        if (
            digest(src) != e["before"]["sha256"]
            or digest(path(k)) != e["after"]["sha256"]
        ):
            raise ValueError(k)
        entries[k] = e
    if len({e["before"]["sha256"] for e in entries.values()}) != len(entries):
        raise ValueError("Duplicate weight")
    if any(
        len(json.loads((ROOT / f"audit_{s}.json").read_text())) != 512
        for s in ["oi", "ufdd"]
    ):
        raise ValueError("Incomplete blind sets")
    if json.loads((OUT / "training.json").read_text())["fit_sha256"] != digest(
        HERE / "fit.py"
    ):
        raise ValueError("Training code drift")
    save(
        LOCK,
        {
            "files": fixed(),
            "models": entries,
            "rules": {k: v.tolist() for k, v in variants().items()},
            "primary": "direct base vs direct zero; counterfactuals diagnostic only",
        },
    )
    print("Locked", len(entries), digest(LOCK))


def verify():
    state = json.loads(LOCK.read_text())
    if state["files"] != fixed() or set(state["models"]) != set(FILES):
        raise ValueError("File changed since freeze")
    return state


if __name__ == "__main__":
    if sys.argv[1] == "seal":
        seal()
    else:
        if LOCK.exists():
            raise ValueError("Frozen")
        batch = list(development())
        for k in sys.argv[2:] or list(FILES):
            setup(k, batch)
