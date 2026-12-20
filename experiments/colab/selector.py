"""Post-NMS dev selection. Promotion requires nonnegative paired benefits in both domains."""

import json
from zipfile import ZipFile

import numpy as np
import onnx

from dataset import decode
from experiments.direction.metrics import external_sample
from experiments.frontier.collect import Detector
from experiments.robust.data import UFDD
from experiments.single.dataset import TRAIN

from .audit import KEY, OUT, ROOT, SOURCE, structural


def dev_slice(domain, offset, count):
    records = json.loads((ROOT / "inputs.json").read_text())["records"][domain + "_dev"]
    np.random.default_rng(240596).shuffle(records)
    records = records[offset : offset + count]
    if len(records) != count:
        raise ValueError("Incomplete dev split")
    return {k: (np.array(b, "d").reshape(-1, 4), np.array(v, bool)) for k, b, v in records}


def dev_score(pred, gt):
    # One all-image count row, repeated for compatibility with the chunked evaluator.
    aps = external_sample(pred, gt, {k: 0 for k in gt}, np.ones((40, 1)))[0]
    false = sum(int(np.any(pred[k][:, 4] >= 0.5)) for k, (b, v) in gt.items() if not len(b))
    return {"ap": aps.tolist(), "empty_false": false, "empty": sum(not len(b) for b, v in gt.values())}


def assess(net, offset, count):
    results = {}
    for domain in ["wider", "ufdd"]:
        gt = dev_slice(domain, offset, count)
        with ZipFile(TRAIN if domain == "wider" else UFDD) as archive:
            pred = {name: net(decode(archive.read(name)))[:, [0, 1, 2, 3, -1]] for name in gt}
        results[domain] = dev_score(pred, gt)
    return results


def choose(results, ref):
    table = {}
    for name, r in results.items():
        diffs = []
        for domain in ("wider", "ufdd"):
            v = np.asarray(r[domain]["ap"]) - results[ref][domain]["ap"]
            diffs.extend(v[[1, 2, 3]] if domain == "wider" else v[:1])
        delta = 100 * np.array(diffs)
        alarms = r["ufdd"]["empty_false"] - results[ref]["ufdd"]["empty_false"]
        table[name] = {
            "delta_pp": delta.tolist(),
            "extra_empty_alarms": alarms,
            "eligible": bool(delta.min() >= 0 and alarms <= 0),
            "value": float(delta.min() + 0.25 * delta.mean()),
        }
    best = max((k for k in table if table[k]["eligible"]), key=lambda k: table[k]["value"])
    return best, table


def set_field(src, spec, dest):
    m = onnx.load(src)
    layers = [
        n
        for n in m.graph.node
        if n.op_type == "Conv" and n.input[1] == "bbox_head.cls_stride_convs.0.1.conv.weight"
    ]
    for n, d in zip(layers, spec, strict=True):
        for a in n.attribute:
            if a.name in ("pads", "dilations"):
                a.ints[:] = [d] * len(a.ints)
    onnx.save(m, dest)
    structural(dest, spec)


def run():
    scores = {}
    original = json.loads((OUT / "training.json").read_text())
    for trial in original["search"]:
        spec = trial["dilation"]
        name = "".join(map(str, spec))
        path = ROOT / f"rf_{name}.onnx"
        set_field(SOURCE, spec, path)
        net = Detector(KEY, file=path)
        scores[name] = assess(net, 0, 64)
        print("screen", name, scores[name], flush=True)
    best, table = choose(scores, "111")
    validation = {}
    for name in dict.fromkeys(("111", "".join(map(str, original["dilation"])), best)):
        validation[name] = assess(Detector(KEY, file=ROOT / f"rf_{name}.onnx"), 64, 128)
    confirmation, details = choose({k: validation[k] for k in dict.fromkeys(("111", best))}, "111")
    report = {
        "screen": scores,
        "comparison": table,
        "selected": best,
        "confirm": validation,
        "confirm_gate": details,
        "retained": confirmation,
        "rule": "On the original 64 frames per domain use deployment NMS and AP50. Reject any loss on WIDER 50/25/10px subsets or UFDD overall, or more empty frame alarms. Confirm on the next 128 dev frames per source. Fall back to 111.",
    }
    (OUT / "selector.json").write_text(json.dumps(report, indent=2) + "\n")
    print("retain", confirmation, flush=True)


if __name__ == "__main__":
    run()
