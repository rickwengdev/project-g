"""Offline paired interventions on the affected stride-16 outputs. No mixed graph is deployed."""

import json
from copy import deepcopy
from time import perf_counter

import numpy as np
import onnx

from experiments.direction.metrics import bootstrap
from experiments.frontier.paired import sample
from experiments.frontier.runtime import Session
from experiments.frontier.wider_ap import LEVELS, annotations, evaluate, flags
from experiments.single.cache import flatten, tensor
from experiments.single.head import CELLS, decode

from .ablation import selected_spec
from .audit import KEY, OUT, ROOT, SOURCE
from .benchmark import verify, wider_images


def instrument(source):
    if selected_spec() != [1, 2, 1]:
        raise ValueError("Probe is specific to the observed middle-level change")
    m = onnx.load(source)
    begin = next(i for i, n in enumerate(m.graph.node) if n.name == "Conv_396")
    end = next(i for i, n in enumerate(m.graph.node) if "bbox_16" in n.output)
    nodes = list(m.graph.node)[begin : end + 1]
    if nodes[0].input[1] != "bbox_head.cls_stride_convs.0.1.conv.weight":
        raise ValueError("Unexpected graph")
    rename = {}
    for n in nodes:
        alt = deepcopy(n)
        alt.name = "probe_" + n.name
        if n == nodes[0]:
            for attr in alt.attribute:
                if attr.name in ("pads", "dilations"):
                    if not all(d == 1 for d in attr.ints):
                        raise ValueError("Expected rate 1")
                    attr.ints[:] = [2] * len(attr.ints)
        for j, k in enumerate(n.input):
            alt.input[j] = rename.get(k, k)
        for j, k in enumerate(n.output):
            rename[k] = "probe_" + k
            alt.output[j] = rename[k]
        m.graph.node.append(alt)
    for idx in (1, 4):
        o = deepcopy(m.graph.output[idx])
        o.name = rename[o.name]
        m.graph.output.append(o)
    onnx.checker.check_model(m)
    out = ROOT / "probe_only.onnx"
    onnx.save(m, out)
    return Session(KEY, 640, True, file=out)


def crossover(out, roi):
    raw = flatten(out[:6])
    alt = flatten([out[0], out[6], out[2], out[3], out[7], out[5]])
    changed = np.flatnonzero((raw != alt).any(1))
    if len(changed) and (changed.min() < 6400 or changed.max() >= 8000):
        raise ValueError("Unexpected level")
    scores = raw.copy()
    scores[:, :2] = alt[:, :2]
    boxes = raw.copy()
    boxes[:, 2:10] = alt[:, 2:10]
    return {
        key: decode(data, CELLS, roi)
        for key, data in [("old", raw), ("score", scores), ("box", boxes), ("both", alt)]
    }


def summarize(predictions, targets):
    samples = {}
    results = {}
    weights = bootstrap(61)
    for key, rows in predictions.items():
        ap = evaluate(rows)
        samples[key] = sample(rows, weights)
        counts = np.zeros(3, int)
        for k, (gt, mask) in annotations().items():
            items = rows[k][rows[k][:, 4] >= 0.5]
            if not len(gt) or not len(items):
                continue
            counted, tp = flags(items, gt, mask)
            counts += np.array([tp[:, 2].sum(), counted[:, 2].sum() - tp[:, 2].sum(), len(items)])
        results[key] = {"ap": ap, "tp": int(counts[0]), "fp": int(counts[1]), "boxes": int(counts[2])}
    errors = {
        key: max(abs(results[key]["ap"][l] - t[l]) * 100 for l in LEVELS) for key, t in targets.items()
    }
    if max(errors.values()) > 0.01:
        raise ValueError(errors)
    z = samples
    score = 0.5 * ((z["score"] - z["old"]) + (z["both"] - z["box"]))
    box = 0.5 * ((z["box"] - z["old"]) + (z["both"] - z["score"]))
    effects = {}
    for name, d in [
        ("score", score),
        ("box", box),
        ("total", z["both"] - z["old"]),
        ("interaction", z["both"] - z["score"] - z["box"] + z["old"]),
    ]:
        interval = np.percentile(d[1:] * 100, [2.5, 97.5], axis=0)
        effects[name] = {
            level: {"pp": float(100 * d[0, i]), "ci95": interval[:, i].tolist()}
            for i, level in enumerate(LEVELS)
        }
    return {"measurements": results, "effects": effects, "endpoint_max_error_pp": errors}


def run(arm):
    verify()
    src = {"initial": SOURCE, "trained": ROOT / "restored_topology.onnx"}[arm]
    net = instrument(src)
    report = json.loads((OUT / "ablation.json").read_text())["ap"]
    keys = ["motion", "search_only"] if arm == "initial" else ["restored", "joint"]
    diagnostics = {k: {} for k in ("old", "score", "box", "both")}
    t = perf_counter()
    for i, (name, img) in enumerate(wider_images()):
        x, roi = tensor(img)
        for key, rows in crossover(net.run(x), roi).items():
            diagnostics[key][name] = rows
        if i % 512 == 0:
            print(arm, i, round(perf_counter() - t, 1), flush=True)
    result = summarize(diagnostics, {"old": report[keys[0]], "both": report[keys[1]]})
    (OUT / f"{arm}_mechanism.json").write_text(json.dumps(result, indent=2) + "\n")
    print(arm, result["effects"], flush=True)


if __name__ == "__main__":
    import sys

    for name in sys.argv[1:]:
        run(name)
