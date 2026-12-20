"""Paired diagnostics. Does not replace the original Colab student or its sealed scores."""

import json
from time import perf_counter

import numpy as np

from experiments.direction.metrics import (
    PROXIES,
    bootstrap,
    comparisons,
    external_sample,
)
from experiments.frontier.collect import Detector
from experiments.frontier.paired import sample
from experiments.frontier.wider_ap import LEVELS, annotations, evaluate
from experiments.robust.evaluate import at_half

from .audit import KEY, SOURCE, structural
from .benchmark import load, previous, verify, wider_images
from .panels import OUT, ROOT, digest, frames, ground_truth

FIELDS = (
    "seed",
    "steps",
    "batch_per_domain",
    "search_per_domain",
    "examples",
    "pcgrad",
    "gpu",
    "device",
    "torch",
    "postcheck_n",
)
SPLITS = ("wider", "oi", "ufdd")


def read(stem):
    return json.loads((OUT / f"{stem}.json").read_text())


def accept(arm):
    if arm not in ("fixed", "nodistill"):
        raise ValueError(arm)
    verify()
    folder = ROOT / (ROOT / f"latest-{arm}").read_text().strip()
    report = json.loads((folder / "result.json").read_text())
    ref = read("training")
    if any(report[k] != ref[k] for k in FIELDS):
        raise ValueError("Training recipe differs")
    if report["nonlinear_distillation"] != (arm == "fixed") or report["dilation"] != [1, 1, 1]:
        raise ValueError("Control flags incorrect")
    source = folder / "student.onnx"
    if digest(source) != report["onnx_sha256"]:
        raise ValueError("Cloud receipt mismatch")
    info = structural(source, [1, 1, 1])
    if not info["backbone_changed"] or info["changed_initializers"] != report["updated"]:
        raise ValueError("End-to-end weight audit failed")
    if (
        digest(SOURCE) != read("graph")["source_sha256"]
        or digest(ROOT / "job.zip") != read("graph")["bundle_sha256"]
    ):
        raise ValueError("Initialization or job changed")
    (ROOT / f"{arm}.onnx").write_bytes(source.read_bytes())
    report["graph_check"] = info
    report["repeated_search_max_error"] = max(
        abs(a["value"] - b["value"]) for a, b in zip(report["search"], ref["search"], strict=True)
    )
    (OUT / f"{arm}_training.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    print("verified", arm, report["steps"], report["conflicts"], info, flush=True)


def detector(arm, coreml=True):
    path = ROOT / f"{arm}.onnx"
    info = read(arm + "_training") if arm in ("fixed", "nodistill") else read("guard")
    if digest(path) != info["onnx_sha256"]:
        raise ValueError("Model mismatch")
    return Detector(KEY, 640, coreml, file=path)


def capture(arm, split):
    model = detector(arm)
    rows = {}
    src = wider_images() if split == "wider" else frames(split)
    start = perf_counter()
    for i, (key, img) in enumerate(src):
        pred = model(img)
        if not np.isfinite(pred).all():
            raise ValueError("Nonfinite output")
        rows[key] = pred[:, [0, 1, 2, 3, -1]].copy()
        if i % 512 == 0:
            print(split, arm, i, round(perf_counter() - start, 1), flush=True)
    dest = ROOT / f"{split}_{arm}.npz"
    with dest.with_suffix(".partial").open("wb") as f:
        np.savez(f, **rows)
    dest.with_suffix(".partial").replace(dest)
    dest.with_suffix(".sha").write_text(digest(dest))
    print("done", split, arm, len(rows), flush=True)


def baseline(split, k):
    if split == "wider":
        if k == "motion":
            return previous("wider", "arm_motion")
        if k in ("balanced", "yolo5m", "yolo11m"):
            from experiments.robust.evaluate import previous as source

            return source(k)
    return load(split, "selected" if k == "joint" else k)


def summarize(arm):
    result = {}
    for s in SPLITS:
        public = s == "wider"
        gt = annotations() if public else ground_truth(s)
        w = bootstrap(61 if public else len(gt))
        mapping = {name: i for i, name in enumerate(sorted(gt))}
        fixed = {}
        values = {}
        controls = ["joint", "motion", "balanced", "yolo5m", "yolo11m"]
        if public:
            controls.append("restored")
        if arm != "fixed":
            controls.append("fixed")
        if arm == "guard":
            controls.append("nodistill")
        for k in [*controls, arm]:
            if k == "restored":
                with np.load(ROOT / "restored.npz") as f:
                    p = {label: f[label] for label in f.files if label != "spec"}
            else:
                p = baseline(s, k)
            fixed[k] = at_half(p, gt, not public)
            rows = sample(p, w) if public else external_sample(p, gt, mapping, w)
            if public:
                np.testing.assert_allclose(rows[0], list(evaluate(p).values()), rtol=0, atol=1e-9)
            else:
                np.testing.assert_allclose(rows[0, 0], fixed[k]["ap50"], atol=1e-9, rtol=0)
            values["selected" if k == arm else k] = rows
        entry = comparisons(values, LEVELS if public else PROXIES, controls)
        entry.update(at_half=fixed, selected=arm, images=len(gt))
        result[s] = entry
        print(
            s, arm, [round(v["ap"] * 100, 4) for v in entry["results"]["selected"].values()], flush=True
        )
    (OUT / f"{arm}_scores.json").write_text(json.dumps(result, indent=2) + "\n")


def run(arm):
    if arm != "guard":
        accept(arm)
    for s in SPLITS:
        capture(arm, s)
    summarize(arm)


if __name__ == "__main__":
    import sys

    run(sys.argv[1])
