"""Bind every graph to the precise evidence that authorized its modification."""

import json
import sys
from time import sleep

import numpy as np

from experiments.l4.build import audit
from experiments.l4.common import ZERO

from . import responses
from .cohorts import panels
from .common import BASE, HERE, OUT, ROOT, digest, save
from .decision import LOCK, METHODS, PLAN, proof, validate, variants
from .models import EXTERNAL, FILES, NEW, capture, compiled, family, inspect, replay


def path(k, method):
    return ROOT / "weights" / f"{k}_{method}.onnx"


def selected(k, method, entry):
    return FILES[k] if method == "base" or entry[method]["abstain"] else path(k, method)


def prep(k, batch):
    if not all(validate(k, kind, deep=True) for kind in METHODS):
        raise ValueError("Refusal certificate does not verify")
    data = variants(k)
    src = FILES[k]
    original = inspect(k, src)
    probe = capture(k)
    raw = [probe(x) for x in batch]
    entry = {
        "family": family(k),
        "source": str(src.relative_to(BASE)),
        "before": original,
        "theta": {a: t.tolist() for a, t in data.items()},
        "proofs": {a: digest(proof(k, a)) for a in METHODS},
    }
    active = []
    for method in METHODS:
        t = data[method]
        file = compiled(k, t, path(k, method))
        if not t.any():
            if file != src or digest(file) != original["sha256"]:
                raise ValueError("Refusal did not preserve the original")
            entry[method] = {
                "abstain": True,
                "changes": [],
                "cost": original,
                "equal_bytes": True,
            }
            continue
        file = path(k, method)
        changes = audit(src, file)
        current = inspect(k, file)
        for metric in (
            "total_mac",
            "nodes",
            "conv_mac",
            "matmul_mac",
            "conv",
            "convtranspose_mac",
        ):
            if original.get(metric, 0) != current.get(metric, 0):
                raise ValueError(f"{metric} changed")
        net = capture(k, file)
        different = count = 0
        maxima = np.zeros(2)
        for x, img in zip(raw, batch, strict=True):
            predicted = replay(k, x, t)
            actual = replay(k, net(img), ZERO)
            if len(actual) != len(predicted):
                different += 1
            elif len(actual):
                err = abs(predicted - actual)
                maxima = np.maximum(maxima, [err[:, :4].max(), err[:, 4].max()])
                count += len(predicted)
        if different > 1 or not count or maxima[0] > 0.05 or maxima[1] > 0.0002:
            raise ValueError(
                f"Changed deployment output {k},{method},{different},{count},{maxima}"
            )
        entry[method] = {
            "abstain": False,
            "changes": changes,
            "cost": current,
            "max_box_px": float(maxima[0]),
            "max_score": float(maxima[1]),
            "different_counts": different,
            "compared": count,
        }
        active.append(method)
        del net
    save(ROOT / "prep" / f"{k}.json", entry)
    print("prepared", k, original["conv_mac"], active, flush=True)


def sources():
    files = [
        HERE / (s + ".py")
        for s in [
            "models",
            "cert",
            "peers",
            "fields",
            "decision",
            "responses",
            "common",
            "build",
            "capture",
            "score",
            "bias",
            "cohorts/panels",
            "frontier/six",
            "frontier/yakhyo",
            "frontier/audit",
        ]
    ]
    files += [
        HERE.parent / (s + ".py")
        for s in [
            "adapt/core",
            "adapt/prior",
            "adapt/project",
            "l4/evaluate",
            "l4/common",
            "l4/anchors",
            "l4/distribution",
            "l4/recipes",
            "l4/registry",
            "l4/convert",
            "l4/distance",
            "l4/exponential",
            "direction/verify_results",
            "frontier/wider_ap",
            "frontier/runtime",
        ]
    ]
    files += [
        panels.LOCK,
        HERE / "protocol.json",
        OUT / "cohorts/scene_sensitivity.json",
        BASE / "reports/adapt/freeze.json",
        BASE / "engine.py",
        BASE / "silicon.py",
        BASE / "kernels.cpp",
    ]
    return {str(p.relative_to(BASE)): digest(p) for p in files}


def seal():
    if LOCK.exists() or (OUT / "main.json").exists() or (ROOT / "heldout").exists():
        raise ValueError("Already frozen or scoring started")
    if digest(panels.LOCK) != PLAN["locked_data"]:
        raise ValueError("Cohort drift")
    if {k: len(panels.table(k)) for k in panels.SPLITS} != PLAN["panels"]:
        raise ValueError("Missing images")
    entries = {}
    for k, file in FILES.items():
        entry = json.loads((ROOT / "prep" / f"{k}.json").read_text())
        if digest(file) != entry["before"]["sha256"]:
            raise ValueError(k)
        for a in METHODS:
            if (
                digest(proof(k, a)) != entry["proofs"][a]
                or digest(selected(k, a, entry)) != entry[a]["cost"]["sha256"]
            ):
                raise ValueError((k, a))
        entries[k] = entry
    if len({e["before"]["sha256"] for e in entries.values()}) != len(entries):
        raise ValueError("Duplicate checkpoints")
    main = sorted(
        k
        for k, v in entries.items()
        if k != "y5p" and v["before"]["conv_mac"] <= 24_000_000_000
    )
    if len(entries) != 27 or len(main) != 18:
        raise ValueError(main)
    save(
        LOCK,
        {
            "models": entries,
            "files": sources(),
            "eligible": main,
            "new_models": sorted(NEW),
            "transfer_only": list(EXTERNAL),
            "seed": PLAN["seed"],
        },
    )
    print("frozen", len(entries), main, digest(LOCK))


def verify():
    state = json.loads(LOCK.read_text())
    if state["files"] != sources() or set(state["models"]) != set(FILES):
        raise ValueError("Changed model or scoring code")
    return state


def run(wait):
    if LOCK.exists():
        raise ValueError("Freeze already set")
    # Old public fit photographs for numerical parity only. No labels.
    from itertools import islice

    batch = [img for _, img in islice(responses.images("real"), 6)]
    todo = {k for k in FILES if not (ROOT / "prep" / f"{k}.json").exists()}
    while todo:
        ready = [k for k in sorted(todo) if all(proof(k, a).exists() for a in METHODS)]
        if not ready:
            if not wait:
                raise ValueError(todo)
            sleep(5)
            continue
        for k in ready:
            prep(k, batch)
            todo.remove(k)


if __name__ == "__main__":
    if sys.argv[1] == "seal":
        seal()
    else:
        run("--wait" in sys.argv)
