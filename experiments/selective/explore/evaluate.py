"""Matched candidate-bank comparisons on public WIDER validation. Development only."""

import json
import sys
from time import perf_counter

import numpy as np

from experiments.frontier.wider_ap import annotations, evaluate

from ..common import OUT, ROOT, digest, save
from . import compare, features, operator, pool, warm

WORK = ROOT / "explore/val"
REPORT = OUT / "explore/val"
ALL = (
    "nms",
    "vote",
    "dynamic",
    "full",
    "fixed_geometry",
    "fixed_score",
    "ap50",
    "ap75",
    "preserve_calibration",
    "unsigned",
    "no_source",
    "equal_precision",
    "no_shift",
)
CHANGES = ("unsigned", "no_source", "equal_precision", "no_shift")


def params(tag):
    meta = json.loads((OUT / "explore/learn" / (tag + ".json")).read_text())
    p = ROOT / "explore/learn" / (tag + ".npz")
    if meta["sha256"] != digest(p):
        raise ValueError("Operator modified")
    return meta, operator.read(p)


def inputs(source, views, threshold=0.05):
    if source == "four":
        if threshold != 0.05:
            raise ValueError("Old predictions are gated at .05")
        sizes = warm.shapes()
        tables = {name: warm.read(name) for name in views}
        for name, wh in sizes.items():
            yield name, wh, warm.bank(tables, views, name, wh)
    elif source == "cuda":
        from . import bank

        yield from bank.stream("val", views, threshold)
    else:
        raise ValueError("Unknown detection source")


def test_image(raw, wh, model, arms):
    result = {}
    for arm in arms:
        if arm in ("nms", "dynamic", "vote", "consensus"):
            result[arm] = pool.predict(raw, *wh, arm)
    other = set(arms) - set(result)
    if not other:
        return result
    t = features.make(raw, *wh)
    if t is None:
        for arm in other:
            result[arm] = np.empty((0, 5), "f")
        return result
    value = operator.infer(t, model)
    for a in other:
        prediction = value if a not in CHANGES else operator.infer(t, model, a)
        result[a] = operator.decode(t, prediction, a)
    return result


def run(tag, arms, *, label=None, views=None, gate=None):
    about, model = params(tag)
    views = views or about["views"]
    threshold = about["threshold"] if gate is None else gate
    label = label or tag
    start = perf_counter()
    outputs = {a: {} for a in arms}
    for i, (key, wh, x) in enumerate(inputs(about["source"], views, threshold)):
        y = test_image(x, wh, model, arms)
        for a in arms:
            outputs[a][key] = y[a]
        if i and i % 1000 == 0:
            print("fused", label, i, round(perf_counter() - start, 2), flush=True)
    result = {
        "tag": tag,
        "operator_sha": about["sha256"],
        "threshold": threshold,
        "views": views,
        "seconds_all_arms": perf_counter() - start,
        "scope": "Development results. Same candidate bank for every listed arm.",
        "arms": {},
    }
    for a in arms:
        preds = outputs.pop(a)
        if set(preds) != set(annotations()):
            raise ValueError("WIDER coverage mismatch")
        p = WORK / f"{label}_{a}.npz"
        compare.store(p, preds)
        y = evaluate(preds)
        z = evaluate(preds, min_iou=0.75)
        result["arms"][a] = {
            "ap50": y,
            "ap75": z,
            "retained": sum(map(len, preds.values())),
            "sha256": digest(p),
        }
        print(
            label,
            a,
            [round(v * 100, 4) for v in y.values()],
            [round(v * 100, 3) for v in z.values()],
            flush=True,
        )
    save(REPORT / f"{label}.json", result)


if __name__ == "__main__":
    run(sys.argv[1], sys.argv[2:] or ALL)
