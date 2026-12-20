"""Bounded Colab experiment: paired local testing and no holdout-based reselection."""

import json
from time import perf_counter
from zipfile import ZipFile

import numpy as np

from dataset import decode
from experiments.direction.base import KEY
from experiments.direction.followup import detector as old
from experiments.direction.metrics import (
    PROXIES,
    bootstrap,
    comparisons,
    external_sample,
)
from experiments.frontier.paired import sample
from experiments.frontier.wider_ap import LEVELS, annotations, cached, evaluate
from experiments.robust.data import OLD, UFDD, digest
from experiments.robust.evaluate import at_half
from experiments.robust.evaluate import previous as archived
from experiments.robust.evaluate import read as previous
from experiments.robust.infer import model
from experiments.single.dataset import VAL, names

from .audit import SOURCE, detector
from .panels import HERE, OUT, PLAN, ROOT, frames, ground_truth

LOCK = OUT / "freeze.json"


def inputs():
    files = [
        HERE / k
        for k in (
            "benchmark.py",
            "train.py",
            "panels.py",
            "remote.py",
            "prepare.py",
            "protocol.json",
            "audit.py",
            "graph.py",
            "ablation.py",
            "timing.py",
        )
    ]
    files += [ROOT / k for k in ("oi.json", "ufdd.json", "inputs.json", "job.zip", "gpu.onnx")]
    files += [OUT / k for k in ("training.json", "graph.json")]
    files += [ROOT / f"{s}_{k}.npz" for s in ("oi", "ufdd") for k in PLAN["comparisons"]]
    files.append(ROOT / "topology.npz")
    files += [
        SOURCE,
        UFDD,
        UFDD.parent / "annotations.zip",
        OLD / "balanced.onnx",
        OLD / "yolo5m.onnx",
        OLD / "yolo11m.onnx",
    ]
    files += [
        HERE.parent / k
        for k in (
            "direction/metrics.py",
            "frontier/wider_ap.py",
            "frontier/collect.py",
            "frontier/paired.py",
            "direction/verify_results.py",
            "robust/evaluate.py",
        )
    ]
    return {str(p.relative_to(HERE.parents[1])): digest(p) for p in files}


def seal():
    if LOCK.exists():
        raise RuntimeError("Already frozen")
    if any((OUT / (s + ".json")).exists() for s in ("oi", "ufdd", "wider")):
        raise RuntimeError("Already scored")
    manifest = {
        "sha256": inputs(),
        "training_only": True,
        "description": "All fits and the four-way dilation search use old fit/dev only. No use of new panel scores or WIDER validation to select deployable weights.",
        "external_panels": {
            k: len(json.loads((ROOT / (k + ".json")).read_text())) for k in ("oi", "ufdd")
        },
    }
    if set(manifest["external_panels"].values()) != {768}:
        raise ValueError("Incomplete panels")
    with LOCK.open("x") as f:
        f.write(json.dumps(manifest, indent=2) + "\n")


def verify():
    expected = json.loads(LOCK.read_text())["sha256"]
    amendment = OUT / "loader_fix.json"
    if amendment.exists():
        fix = json.loads(amendment.read_text())
        source = "experiments/colab/benchmark.py"
        if fix["freeze_sha256"] != digest(LOCK) or fix["before"] != expected[source]:
            raise ValueError("Wrong original evaluation manifest")
        expected[source] = fix["after"]
    if expected != inputs():
        raise ValueError("Changed model, cohort or evaluator")


def wider_images():
    with ZipFile(VAL) as z:
        for k in names("val"):
            yield k, decode(z.read("WIDER_val/images/" + k))


def net(name):
    if name == "selected":
        return detector()
    if name == "balanced":
        return old(name)
    return model(name)


def collect(split, key):
    output = ROOT / f"{split}_{key}.npz"
    if (
        output.exists()
        and output.with_suffix(".sha").exists()
        and digest(output) == output.with_suffix(".sha").read_text()
    ):
        return
    predict = net(key)
    predictions = {}
    src = frames(split) if split != "wider" else wider_images()
    start = perf_counter()
    for i, (name, img) in enumerate(src):
        rows = predict(img)
        if not np.isfinite(rows).all():
            raise ValueError("Non-finite output")
        predictions[name] = rows[:, [0, 1, 2, 3, -1]].copy()
        if i % 512 == 0:
            print(split, key, i, round(perf_counter() - start, 1), flush=True)
    with output.with_suffix(".tmp").open("wb") as f:
        np.savez(f, **predictions)
    output.with_suffix(".tmp").replace(output)
    output.with_suffix(".sha").write_text(digest(output))
    print("complete", split, key, len(predictions), flush=True)


def load(split, key):
    path = ROOT / f"{split}_{key}.npz"
    if digest(path) != path.with_suffix(".sha").read_text():
        raise ValueError("Changed predictions")
    with np.load(path) as f:
        return dict(f)


def candidates(split):
    yield "selected", load(split, "selected")
    if split == "wider":
        yield "stock", cached(KEY + "_640")
        yield "motion", previous("wider", "arm_motion")
        for k in ("balanced", "yolo5m", "yolo11m"):
            yield k, archived(k)
        yield "robust", previous("wider", "robust")
        yield "protected", previous("wider", "protected")
    else:
        for key in PLAN["comparisons"]:
            yield key, load(split, key)


def score(split):
    public = split == "wider"
    gt = annotations() if public else ground_truth(split)
    order = {k: i for i, k in enumerate(sorted(gt))}
    w = bootstrap(61 if public else len(gt))
    results = {}
    fixed = {}
    for name, rows in candidates(split):
        fixed[name] = at_half(rows, gt, not public)
        if public:
            values = sample(rows, w)
            np.testing.assert_allclose(values[0], list(evaluate(rows).values()), rtol=0, atol=1.0e-9)
        else:
            values = external_sample(rows, gt, order, w)
            np.testing.assert_allclose(values[0, 0], fixed[name]["ap50"], rtol=0, atol=1.0e-9)
        results[name] = values
    summary = comparisons(
        results, LEVELS if public else PROXIES, tuple(k for k in results if k != "selected")
    )
    if not public:
        count = sum(not len(t) for t, v in gt.values())
        summary["target_faces"] = sum(int(v.sum()) for t, v in gt.values())
        summary["any_false_alarm_pct"] = {
            key: 100 * item["empty_images_with_fp_at_half"] / count for key, item in fixed.items()
        }
    summary.update(
        at_half=fixed, images=len(gt), empty=sum(not len(t) for t, v in gt.values()), freeze=digest(LOCK)
    )
    (OUT / (split + ".json")).write_text(json.dumps(summary, indent=2) + "\n")
    print("scored", split, flush=True)


def run():
    verify()
    for split in ("wider", "oi", "ufdd"):
        collect(split, "selected")
    for split in ("oi", "ufdd"):
        for k in PLAN["comparisons"]:
            collect(split, k)
    verify()
    for split in ("wider", "oi", "ufdd"):
        score(split)


if __name__ == "__main__":
    import sys

    if sys.argv[1] == "controls":
        for split in ("oi", "ufdd"):
            for name in PLAN["comparisons"]:
                collect(split, name)
    elif sys.argv[1] == "seal":
        seal()
    elif sys.argv[1] == "run":
        run()
    else:
        raise ValueError("Choose controls, seal, or run")
