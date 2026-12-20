"""Choose how much of the update to retain in each block using only development data."""

import json
from copy import deepcopy
from itertools import product
from zipfile import ZipFile

import numpy as np
import onnx
from onnx import numpy_helper
from scipy.special import expit, logit

from dataset import decode
from experiments.frontier.runtime import Session
from experiments.single.cache import tensor
from experiments.single.head import LEVEL, layout
from experiments.single.head import decode as decode_cells

from .audit import KEY, OUT, ROOT, SOURCE, structural
from .benchmark import verify
from .controls import detector, read
from .panels import digest
from .selector import TRAIN, UFDD, dev_score, dev_slice

GRID = (0.0, 0.25, 1.0)
MAIN = (0.0, 0.0, 0.0)
FIXED = (1.0, 1.0, 1.0)


def group(name):
    if name.startswith("bbox_head.stride_cls."):
        return 1
    if name.startswith(("bbox_head.stride_reg.", "bbox_head.scales.")):
        return 2
    return 0


def interpolate(spec):
    if len(spec) != 3 or any(t not in GRID for t in spec):
        raise ValueError("Unexpected update")
    src = onnx.load(SOURCE)
    learned = onnx.load(ROOT / "fixed.onnx")
    for x, y in zip(src.graph.initializer, learned.graph.initializer, strict=True):
        if x.name != y.name or x.dims != y.dims:
            raise ValueError("Misaligned tensors")
        amount = spec[group(x.name)]
        if not amount or x == y:
            continue
        if amount == 1:
            x.CopyFrom(y)
        else:
            base = numpy_helper.to_array(x).astype("d")
            other = numpy_helper.to_array(y).astype("d")
            x.CopyFrom(numpy_helper.from_array((base + amount * (other - base)).astype("f"), x.name))
    return src


def instrument(alpha):
    # Offline only. Expose the two linear endpoints at the same features.
    # A deployable model is always rebuilt separately without the extra outputs.
    m = interpolate((alpha, 0.0, 0.0))
    learned = onnx.load(ROOT / "fixed.onnx")
    heads, s0 = layout(m)
    _, s1 = layout(learned)
    tensors = {p.name: p for p in learned.graph.initializer}
    names = set()
    for pair in heads[0]:
        for k in pair:
            alt = deepcopy(tensors[k])
            alt.name = "updated_" + k
            m.graph.initializer.append(alt)
            names.add(k)
    source = [n for n in m.graph.node if n.op_type == "Conv" and n.input[1] in names]
    if len(source) != 6:
        raise ValueError("Wrong head count")
    for i, n in enumerate(source):
        tag = "endpoint_" + str(i)
        alt = deepcopy(n)
        alt.name = tag
        alt.output[0] = tag
        alt.input[1] = "updated_" + n.input[1]
        alt.input[2] = "updated_" + n.input[2]
        m.graph.node.append(alt)
        size = 80 >> (i // 2)
        channels = (2, 8)[i % 2]
        m.graph.output.append(
            onnx.helper.make_tensor_value_info(tag, onnx.TensorProto.FLOAT, [1, channels, size, size])
        )
    onnx.checker.check_model(m)
    path = ROOT / "development_only.onnx"
    onnx.save(m, path)
    return Session(KEY, 640, True, file=path), s0, s1


def decode_grid(outputs, s0, s1, roi):
    z0 = np.vstack([p.reshape(-1, 2) for p in outputs[:3]])
    z1 = np.vstack([p[0].transpose(1, 2, 0).reshape(-1, 2) for p in outputs[6::2]])
    idx = np.flatnonzero(np.maximum(z0, expit(z1)).max(1) > 0.05)
    prob = z0[idx]
    z0 = logit(prob.clip(1.0e-12, 1.0 - 1.0e-7))
    z1 = z1[idx]
    a = np.vstack([p.reshape(-1, 8) for p in outputs[3:6]])[idx]
    b = np.vstack([p[0].transpose(1, 2, 0).reshape(-1, 8) for p in outputs[7::2]])[idx]
    level = LEVEL[idx]
    base = a / s0[level, None]
    for cls, reg in product(GRID, repeat=2):
        scores = prob if cls == 0 else expit(z0 + cls * (z1 - z0))
        scales = s0 + reg * (s1 - s0)
        distances = a if reg == 0 else (base + reg * (b - base)) * scales[level, None]
        yield (cls, reg), decode_cells(np.column_stack([scores, distances]), idx, roi)


def search():
    metrics = {s: {} for s in product(GRID, repeat=3)}
    for alpha in GRID:
        net, s0, s1 = instrument(alpha)
        for name, zpath in [("wider", TRAIN), ("ufdd", UFDD)]:
            gt = dev_slice(name, 192, 160)
            pred = {k: {} for k in product(GRID, repeat=2)}
            with ZipFile(zpath) as z:
                for key in gt:
                    x, roi = tensor(decode(z.read(key)))
                    for heads, rows in decode_grid(net.run(x), s0, s1, roi):
                        pred[heads][key] = rows
            for heads, items in pred.items():
                metrics[(alpha, *heads)][name] = dev_score(items, gt)
        print("trunk", alpha, "done", flush=True)
    return metrics


def delta(item, base):
    d = 100 * (np.array(item["wider"]["ap"][1:]) - base["wider"]["ap"][1:])
    d = np.r_[d, 100 * (item["ufdd"]["ap"][0] - base["ufdd"]["ap"][0])]
    alarms = item["ufdd"]["empty_false"] - base["ufdd"]["empty_false"]
    return {
        "delta_pp": d.tolist(),
        "empty_change": alarms,
        "value": float(d.min() + 0.25 * d.mean()),
        "eligible": bool(d.min() >= -0.05 and alarms <= 0),
    }


def run():
    from .selector import assess

    verify()
    fixed = read("fixed_training")
    if fixed["onnx_sha256"] != digest(ROOT / "fixed.onnx"):
        raise ValueError("Wrong fixed weights")
    trials = search()
    results = {key: dict(report, **delta(report, trials[MAIN])) for key, report in trials.items()}
    best = max((key for key, v in results.items() if v["eligible"]), key=lambda k: results[k]["value"])
    # If identity wins, keep it and retain a separate diagnostic nonzero candidate.
    nonzero = max((k for k in results if k != MAIN), key=lambda k: results[k]["value"])
    choice = nonzero if best == MAIN else best
    selected = interpolate(choice)
    path = ROOT / "guard.onnx"
    onnx.save(selected, path)
    check = structural(path, [1, 1, 1])
    from experiments.frontier.collect import Detector

    # Verify that endpoint replays coincide with the independently exported graphs.
    staged = Detector(KEY, file=path)
    base = Detector(KEY, file=SOURCE)
    controls = {MAIN: base, FIXED: detector("fixed"), choice: staged}
    for spec, model in controls.items():
        actual = assess(model, 192, 160)
        for domain in ("wider", "ufdd"):
            np.testing.assert_allclose(
                actual[domain]["ap"], trials[spec][domain]["ap"], atol=2.0e-5, rtol=0
            )
    before = assess(base, 352, 160)
    after = assess(staged, 352, 160)
    confirmation = delta(after, before)
    safe = bool(best != MAIN and confirmation["eligible"] and confirmation["value"] > 0)
    report = {
        "spec": choice,
        "best": best,
        "graph": check,
        "onnx_sha256": digest(path),
        "selected_on_dev": best != MAIN,
        "confirmed": safe,
        "decision": "guard" if safe else "motion",
        "screen": {str(k): v for k, v in results.items()},
        "confirmation": confirmation,
        "before": before,
        "after": after,
    }
    (OUT / "guard.json").write_text(json.dumps(report, indent=2) + "\n")
    print("chosen", choice, "decision", report["decision"], confirmation, flush=True)


if __name__ == "__main__":
    run()
