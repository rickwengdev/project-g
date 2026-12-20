"""Run the selected dilation without any training as a matched public control."""

import json
import sys
from time import perf_counter

import numpy as np
import onnx

from experiments.direction.metrics import bootstrap
from experiments.frontier.collect import Detector
from experiments.frontier.paired import sample
from experiments.frontier.wider_ap import LEVELS, evaluate

from .audit import KEY, OUT, ROOT, SOURCE, STUDENT, structural
from .benchmark import load, previous, wider_images


def selected_spec():
    if (OUT / "training.json").is_file():
        return json.loads((OUT / "training.json").read_text())["dilation"]
    rows = [
        json.loads(k)
        for k in (ROOT / "retry.log").read_text().splitlines()
        if k.startswith('{"stage": "topology"')
    ]
    if len(rows) != 4:
        raise ValueError("Search incomplete")
    return min(rows, key=lambda k: k["value"])["dilation"]


def capture(restore=False):
    spec = [1, 1, 1] if restore else selected_spec()
    source = onnx.load(STUDENT if restore else SOURCE)
    layers = [
        n
        for n in source.graph.node
        if n.op_type == "Conv" and n.input[1] == "bbox_head.cls_stride_convs.0.1.conv.weight"
    ]
    for node, d in zip(layers, spec, strict=True):
        for a in node.attribute:
            if a.name in ("pads", "dilations"):
                a.ints[:] = [d] * len(a.ints)
    path = ROOT / ("restored_topology.onnx" if restore else "unchanged_weights.onnx")
    onnx.save(source, path)
    if bool(structural(path, spec)["changed_initializers"]) != restore:
        raise ValueError("Weight mismatch")
    net = Detector(KEY, file=path)
    rows = {}
    start = perf_counter()
    for i, (key, img) in enumerate(wider_images()):
        p = net(img)
        rows[key] = p[:, [0, 1, 2, 3, -1]].copy()
        if i % 512 == 0:
            print("topology", i, round(perf_counter() - start, 1), flush=True)
    np.savez(ROOT / ("restored.npz" if restore else "topology.npz"), spec=spec, **rows)
    print("done topology", len(rows), flush=True)


def report():
    with np.load(ROOT / "topology.npz") as f:
        if f["spec"].tolist() != selected_spec():
            raise ValueError("Selection mismatch")
        baseline = {k: f[k] for k in f.files if k != "spec"}
    with np.load(ROOT / "restored.npz") as f:
        if f["spec"].tolist() != [1, 1, 1]:
            raise ValueError("Wrong restored topology")
        restored = {k: f[k] for k in f.files if k != "spec"}
    samples = {}
    result = {"dilation": selected_spec(), "ap": {}, "changes": {}}
    weights = bootstrap(61)
    for k, pred in [
        ("motion", previous("wider", "arm_motion")),
        ("search_only", baseline),
        ("restored", restored),
        ("joint", load("wider", "selected")),
    ]:
        samples[k] = sample(pred, weights)
        result["ap"][k] = evaluate(pred)
        np.testing.assert_allclose(samples[k][0], list(result["ap"][k].values()), atol=1e-9, rtol=0)
    for a, b in [
        ("search_only", "motion"),
        ("joint", "search_only"),
        ("joint", "motion"),
        ("restored", "motion"),
        ("joint", "restored"),
    ]:
        delta = 100 * (samples[a] - samples[b])
        ci = np.percentile(delta[1:], [2.5, 97.5], axis=0)
        result["changes"][a + "_minus_" + b] = {
            name: {"pp": float(delta[0, i]), "ci95": ci[:, i].tolist()} for i, name in enumerate(LEVELS)
        }
    (OUT / "ablation.json").write_text(json.dumps(result, indent=2) + "\n")


if __name__ == "__main__":
    if sys.argv[1] == "capture":
        capture()
    elif sys.argv[1] == "restore":
        capture(True)
    elif sys.argv[1] == "report":
        report()
    else:
        raise ValueError("Choose capture, restore or report")
