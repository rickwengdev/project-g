"""A separate development-only intervention and two new audit panels. No promotion on audit data."""

import json
import sys
from pathlib import Path

import numpy as np

from experiments.direction.metrics import (
    PROXIES,
    bootstrap,
    comparisons,
    external_sample,
)
from experiments.frontier.paired import sample
from experiments.frontier.wider_ap import LEVELS, annotations, evaluate
from experiments.robust.evaluate import at_half
from experiments.robust.infer import model

from .audit import OUT, ROOT, SOURCE
from .benchmark import load, verify
from .controls import baseline, capture, detector, read
from .new_panel import ground_truth, images
from .panels import digest

LOCK = OUT / "intervention_freeze.json"
NAMES = ("motion", "fixed", "guard")


def artifacts():
    folder = Path(__file__).parent
    files = [
        folder / p
        for p in (
            "intervention.json",
            "controls.py",
            "selector.py",
            "guard.py",
            "recovery.py",
            "new_panel.py",
        )
    ]
    files += [
        SOURCE,
        ROOT / "fixed.onnx",
        ROOT / "guard.onnx",
        ROOT / "audit_oi.json",
        ROOT / "audit_ufdd.json",
        OUT / "guard.json",
        OUT / "fixed_training.json",
        OUT / "freeze.json",
        OUT / "loader_fix.json",
    ]
    return {str(p.resolve().relative_to(folder.resolve().parents[1])): digest(p) for p in files}


def seal():
    verify()
    if LOCK.exists() or any((OUT / f"audit_{s}.json").exists() for s in ("oi", "ufdd")):
        raise ValueError("Do not reseal")
    counts = {s: len(json.loads((ROOT / f"audit_{s}.json").read_text())) for s in ("oi", "ufdd")}
    if set(counts.values()) != {512}:
        raise ValueError("Wrong sample")
    record = {
        "sha256": artifacts(),
        "counts": counts,
        "status": "Exploratory after primary failure. No secondary audit score used for selection. Use all images and fixed score cutoff 0.5. No reselection.",
    }
    with LOCK.open("x") as f:
        f.write(json.dumps(record, indent=2) + "\n")


def check():
    if artifacts() != json.loads(LOCK.read_text())["sha256"]:
        raise ValueError("Changed intervention")


def collect(split, arm):
    key = f"audit_{split}"
    dest = ROOT / f"{key}_{arm}.npz"
    if (
        dest.exists()
        and dest.with_suffix(".sha").exists()
        and digest(dest) == dest.with_suffix(".sha").read_text()
    ):
        return
    net = model("motion") if arm == "motion" else detector(arm)
    preds = {}
    for k, img in images(split):
        p = net(img)
        if not np.isfinite(p).all():
            raise ValueError(k)
        preds[k] = p[:, [0, 1, 2, 3, -1]].copy()
    with dest.with_suffix(".partial").open("wb") as f:
        np.savez(f, **preds)
    dest.with_suffix(".partial").replace(dest)
    dest.with_suffix(".sha").write_text(digest(dest))
    print("audit", split, arm, len(preds), flush=True)


def score(split):
    public = split == "wider"
    gt = annotations() if public else ground_truth(split)
    groups = {k: i for i, k in enumerate(sorted(gt))}
    draws = bootstrap(61 if public else len(gt))
    stats = {}
    fixed = {}
    for arm in NAMES:
        pred = baseline(split, arm) if public else load("audit_" + split, arm)
        fixed[arm] = at_half(pred, gt, not public)
        if public:
            result = sample(pred, draws)
            np.testing.assert_allclose(result[0], list(evaluate(pred).values()), atol=1e-9, rtol=0)
        else:
            result = external_sample(pred, gt, groups, draws)
            np.testing.assert_allclose(result[0, 0], fixed[arm]["ap50"], atol=1e-9, rtol=0)
        stats["selected" if arm == "guard" else arm] = result
    summary = comparisons(stats, LEVELS if public else PROXIES, ("motion", "fixed"))
    summary.update(
        at_half=fixed,
        images=len(gt),
        selected="guard",
        empty=sum(not len(t) for t, _ in gt.values()),
        freeze=digest(LOCK),
        retained_on_dev=read("guard")["decision"],
    )
    (OUT / f"audit_{split}.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(
        "scored",
        split,
        [round(v["ap"] * 100, 4) for v in summary["results"]["selected"].values()],
        flush=True,
    )


def run():
    check()
    capture("guard", "wider")
    for split in ("oi", "ufdd"):
        for name in NAMES:
            collect(split, name)
    check()
    for split in ("wider", "oi", "ufdd"):
        score(split)


if __name__ == "__main__":
    {"seal": seal, "run": run}[sys.argv[1]]()
