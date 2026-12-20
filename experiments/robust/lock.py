"""Seal the inputs, all deployable tensors, sampling plan, scoring code and controls."""

import json

from experiments.frontier.assets import path

from .data import HERE, OLD, OUT, PLAN, ROOT, UFDD, digest
from .head import KEY

RECORD = OUT / "freeze.json"
STAGES = (
    "cache",
    "data",
    "evaluate",
    "finalize",
    "head",
    "infer",
    "learn",
    "lock",
    "panels",
    "replay",
    "selection",
    "strata",
    "run",
)


def bundle():
    repo = HERE.parents[1]
    source = [HERE / (k + ".py") for k in STAGES] + [HERE / "protocol.json"]
    for folder in ["direction", "frontier", "single"]:
        source.extend(sorted((repo / "experiments" / folder).glob("*.py")))
        source.extend(sorted((repo / "experiments" / folder).glob("*.json")))
    source.extend(
        repo / name
        for name in (
            "engine.py",
            "native.py",
            "silicon.py",
            "kernels.cpp",
            "dataset.py",
            "requirements.lock",
        )
    )
    assets = [
        ROOT / f
        for f in (
            "robust.onnx",
            "motion.onnx",
            "rank_only.onnx",
            "frozen.npz",
            "routing.json",
            "new.json",
            "oi.json",
            *PLAN["openimages"],
        )
    ]
    assets.extend(
        [
            path(KEY),
            UFDD,
            OLD / "annotations.zip",
            OLD / "followup.npz",
            OLD / "balanced.onnx",
            OLD / "yolo5m.onnx",
            OLD / "yolo11m.onnx",
            OUT / "final.json",
        ]
    )
    return {str(p.relative_to(repo)): digest(p) for p in sorted(source + assets)}


def verify():
    record = json.loads(RECORD.read_text())
    if record["sha256"] != bundle():
        raise ValueError("Experiment changed after freeze")
    return digest(RECORD)


def seal():
    if RECORD.exists():
        raise FileExistsError("Do not replace an existing freeze")
    if any((OUT / f"{k}.json").exists() for k in ("oi", "ufdd", "wider")):
        raise ValueError("Results already present")
    images = {k: len(json.loads((ROOT / f"{k}.json").read_text())) for k in ("oi", "new")}
    if images != {"oi": 1200, "new": 1024}:
        raise ValueError("Invalid held-out cohort")
    record = {
        "sha256": bundle(),
        "counts": images,
        "selected": "g1h1q1d1",
        "scope": "Fixed after development only. Prior UFDD val and fresh panels retire to dev and fit, respectively. New Open Images and unused UFDD scores are never used for tuning. Open Images metadata used to stratify presence only before locking.",
        "inference": "The exported robust ONNX is the primary endpoint. Stock scores in the diagnostic trace are derived from the original model. Separate motion pass and full model pass verify trace accuracy on both held-out datasets. Reject replay if AP max abs error exceeds 0.01pp.",
        "selection": "Pilot strength .20 traded away larger faces. Select scale-weight and gain by dev risk subject to <=0.02pp loss per WIDER height group and non-decreasing UFDD AP50 / non-increasing false-positive image count. Common gain for all main ablations.",
    }
    with RECORD.open("x") as f:
        f.write(json.dumps(record, indent=2) + "\n")


if __name__ == "__main__":
    seal()
