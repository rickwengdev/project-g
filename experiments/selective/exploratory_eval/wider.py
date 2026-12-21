"""Reusable WIDER validation-only assessment on frozen development prediction banks."""

from __future__ import annotations

import argparse
import gc
import json
import re
import resource
import sys
from pathlib import Path
from time import perf_counter

import numpy as np

from experiments.frontier.assets import LOCAL, path
from experiments.frontier.wider_ap import annotations, flags
from experiments.selective.common import BASE, OUT, digest, save
from experiments.selective.explore import compare, warm

from .assess import evaluate

TARGET = OUT / "exploratory_eval"
BANKS = {
    "y7": BASE / "data/adapt/public_y7_base.npz",
    "high": LOCAL / "scrfd10_1280.npz",
    **{
        f"quartet_{a}": warm.WORK / f"warm_quartet_{a}.npz"
        for a in ("nms", "vote", "dynamic")
    },
}


def rss():
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / (
        1024**2 if sys.platform == "darwin" else 1024
    )


def manifest(extra):
    files = dict(BANKS)
    for item in extra:
        k, eq, raw = item.partition("=")
        if not eq or not re.fullmatch(r"[a-zA-Z][a-zA-Z0-9_-]*", k) or k in files:
            raise ValueError("Pass a unique label=FILE.npz for each candidate")
        p = Path(raw).expanduser().resolve()
        if p.suffix != ".npz" or any(
            part in {"finalset", "reserve", "cohorts"} for part in p.parts
        ):
            raise ValueError("Development predictions only")
        files[k] = p
    return files


def contrasts(files):
    # Include all six non-y7 pairings of the five original methods. External
    # candidates are also contrasted to the two strongest reference fusions.
    return {
        k + "_vs_" + ref: (ref, k)
        for i, k in enumerate(files)
        for ref in list(files)[1:i]
        if ref in BANKS
    }


def verify_bank(pred, gt):
    if set(gt) != set(pred):
        raise ValueError("WIDER source IDs differ")
    count = 0
    for p in pred.values():
        if (
            p.ndim != 2
            or p.shape[1] != 5
            or not np.isfinite(p).all()
            or (p[:, 2:4] <= 0).any()
            or (np.diff(p[:, 4]) > 0).any()
        ):
            raise ValueError("Malformed sorted prediction bank")
        count += len(p)
    return count


def crosscheck(pred, gt, record, iou):
    """Independent direct check using the project's pre-existing inclusive flags."""
    budgets = list(record)
    limits = np.array(
        [
            record[b]["exclude_score_le"]
            if record[b]["exclude_score_le"] is not None
            else -np.inf
            for b in budgets
        ]
    )
    totals = np.zeros((len(budgets), 3), np.int64)
    for k, (boxes, mask) in gt.items():
        x = pred[k]
        if not len(x):
            continue
        include, tp = flags(x, boxes, mask[:, None], min_iou=iou)
        selected = x[:, 4].astype("d")[:, None] > limits[None]
        y = np.column_stack([tp, include & ~tp, ~include]).astype(np.int64)
        totals += selected.astype(np.int64).T @ y
    reported = np.array(
        [
            [record[b][key] for key in ("tp", "fp", "ignored_predictions")]
            for b in budgets
        ]
    )
    np.testing.assert_array_equal(totals, reported)


def run(
    extra=(),
    draws=2000,
    seed=24122317,
    fppi=(0.01, 0.1, 1.0),
    iou=0.5,
    filename="wider_hard",
):
    if not re.fullmatch(r"[A-Za-z0-9_-]+", filename):
        raise ValueError("Expected a report basename")
    start = perf_counter()
    files = manifest(extra)
    gt = {k: (b, v[:, 2]) for k, (b, v) in annotations().items()}
    groups = {k: k.split("/")[0] for k in gt}
    if len(set(groups.values())) != 61 or sum(v.sum() for b, v in gt.values()) != 31958:
        raise ValueError("Unexpected WIDER development release")
    image_wh = warm.shapes()
    pred = {}
    source = {}
    for k, p in files.items():
        if p.stat().st_size > 120_000_000:
            raise ValueError("Unexpectedly large individual archive")
        pred[k] = warm.read(k) if k in ("y7", "high") else compare.read(p)
        source[k] = {"name": p.name, "sha256": digest(p), "n": verify_bank(pred[k], gt)}
        print(k, source[k]["n"], "RSS MiB", round(rss(), 1), flush=True)
    info = evaluate(
        pred,
        gt,
        baseline="y7",
        image_wh=image_wh,
        scene_ids=groups,
        draws=draws,
        seed=seed,
        fppi=fppi,
        iou=iou,
        contrasts=contrasts(files),
        wider_protocol=True,
    )
    print("Statistics ready. peak MiB", round(rss(), 1), flush=True)
    for k, p in pred.items():
        crosscheck(p, gt, info["methods"][k], iou)
        print(
            k,
            [
                (b, r["tp"], r["fp"], round(100 * r["recall"], 3))
                for b, r in info["methods"][k].items()
            ],
            flush=True,
        )
    del pred
    gc.collect()
    info["development"] = {
        "source": "WIDER validation hard, paired 61-event bootstrap, no independent test claim",
        "inputs": source,
        "truth_sha256": {
            n: digest(path(n)) for n in ("wider_face_val.mat", "wider_hard_val.mat")
        },
        "checks": "hard TP, FP and ignore totals agree with project flags at every cutoff",
        "candidate_bank": list(warm.VIEWS["quartet"]),
        "resources": {"seconds": perf_counter() - start, "peak_mib": rss()},
        "module_sha256": {
            p.name: digest(p)
            for p in sorted(Path(__file__).parent.glob("*.py"))
            if not p.name.startswith("test_")
        },
    }
    save(TARGET / (filename + ".json"), info)
    print(json.dumps(info["development"]["resources"]), flush=True)
    return info


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--candidate", action="append", default=[], dest="extra")
    parser.add_argument("--draws", type=int, default=2000)
    parser.add_argument("--seed", type=int, default=24122317)
    parser.add_argument("--fppi", nargs="+", type=float, default=[0.01, 0.1, 1.0])
    parser.add_argument("--iou", type=float, default=0.5)
    parser.add_argument("--filename", default="wider_hard")
    run(**vars(parser.parse_args()))
