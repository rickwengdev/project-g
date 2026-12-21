"""Controlled WIDER outputs with original, fitted, and relocated transformations."""

from __future__ import annotations

import argparse
import gc

import cv2
import numpy as np

if __package__:
    from experiments.selective.public import pg_metrics as metrics
    from experiments.selective.public import pg_models as models
    from experiments.selective.public import pg_worker as engine

    from . import layout
else:
    import layout
    import pg_metrics as metrics
    import pg_models as models
    import pg_worker as engine

ARMS = (
    "base",
    "canonical",
    "ideal_before",
    "frozen_members",
    "folded",
    "average",
    "relocated",
)


def kept(raw, nms):
    index = np.arange(len(raw))
    if len(index) > 5000:
        index = np.argsort(-raw[:, 4], kind="stable")[:5000]
    values = raw[index]
    if not len(values):
        return index
    if len(values) < 48:
        ids = np.asarray(
            cv2.dnn.NMSBoxes(values[:, :4].tolist(), values[:, 4].tolist(), 0.05, 0.4),
            int,
        ).ravel()
        return index[ids]
    buf = np.zeros((len(values), 15), "f")
    buf[:, :4] = values[:, :4]
    buf[:, 14] = values[:, 4]
    ids = np.empty(len(values), "i")
    n = nms._api.g_nms(buf.ctypes.data, len(values), 1024, ids.ctypes.data)
    if not 0 < n <= len(values):
        raise ArithmeticError("NMS count")
    return index[ids[: min(n, 750)]]


def select(rows, nms):
    indices = []
    output = []
    for raw in rows:
        chosen = kept(raw, nms)
        selected = raw[chosen]
        if not np.array_equal(selected, nms(raw)):
            raise ArithmeticError("Different NMS decision")
        indices.append(chosen)
        output.append(selected)
    return indices, output


def changes(a, b):
    return {
        "images": sum(int(not np.array_equal(i, j)) for i, j in zip(a, b, strict=True)),
        "exits": sum(len(set(i) - set(j)) for i, j in zip(a, b, strict=True)),
        "entries": sum(len(set(j) - set(i)) for i, j in zip(a, b, strict=True)),
    }


def errors(a, b):
    maximum = 0.0
    count = 0
    squares = 0.0
    for p, q in zip(a, b, strict=True):
        if p.shape != q.shape or not np.array_equal(p[:, 4], q[:, 4]):
            raise ArithmeticError("Score or pre-NMS membership changed")
        diff = (p[:, :4] - q[:, :4]).astype("d")
        maximum = max(maximum, float(np.max(abs(diff), initial=0.0)))
        count += diff.size
        squares += float(np.sum(diff * diff))
    return {"rows": count // 4, "max": maximum, "rms": float(np.sqrt(squares / count))}


def run_pair(entry, source, read, frames, nms, targets, counts, boxes, deadline, cuda):
    raw = models.recover(entry, source, read)
    code = entry["coordinate"]
    key = entry["key"]
    result = {"key": key, "fingerprint": frames.fingerprint, "weights": {}, "arms": {}}
    payload = {}

    def collect(label, blob, meta=None):
        engine.check_time(deadline, 10)
        slots = frames if meta is None else layout.Proxy(frames, meta)
        spec = entry if meta is None else layout.decoder(entry, meta)
        digest = models.sha(blob)
        if digest != entry["expected"][label]:
            raise ValueError("Incorrect build for " + label)
        rows, before, provider = engine.collect(
            blob, spec, slots, lambda p: p, cuda=cuda, deadline=deadline
        )
        result["weights"][label] = {
            "sha": digest,
            "execution": provider,
            "images": len(rows),
            "rows": int(sum(before)),
        }
        engine.emit("execution", key=key, arm=label, images=len(rows))
        return rows

    def record(name, rows):
        data, tr = metrics.evidence(rows, targets, sizes, boxes=True)
        if name in entry["traces"] and tr != entry["traces"][name]:
            raise ValueError("Did not recreate prior output " + name)
        encoded = metrics.pack(data)
        result["arms"][name] = {
            "sha": models.sha(encoded),
            "trace": tr,
            "scores": metrics.summarize(data, counts),
        }
        payload[f"{key}_{name}.npz"] = encoded

    source_rows = collect("base", raw)
    sizes = list(map(len, source_rows))
    index, original = select(source_rows, nms)
    record("base", original)
    direct = [
        layout.shift(p, frame[0], code["recipe"]["move"])
        for p, frame in zip(source_rows, frames.scales, strict=True)
    ]
    record("canonical", [p[idx] for p, idx in zip(direct, index, strict=True)])
    before, pre = select(direct, nms)
    record("ideal_before", pre)
    result["ideal_vs_original"] = changes(index, before)
    del source_rows, original, pre
    folded = collect("folded", models.physical(entry, "folded", raw, read))
    result["fold_error"] = errors(folded, direct)
    record("frozen_members", [p[idx] for p, idx in zip(folded, index, strict=True)])
    selected, observed = select(folded, nms)
    record("folded", observed)
    result["fold_vs_original"] = changes(index, selected)
    del folded, observed, selected
    average = collect("average", layout.build(raw, code["mean"]["recipe"]))
    errors(average, direct)
    record("average", [nms(p) for p in average])
    del average
    fixed = collect("relocated", layout.build(raw, code["recipe"]), code["recipe"])
    result["fixed_error"] = errors(fixed, direct)
    if result["fixed_error"]["max"] > 0.025:
        raise ArithmeticError("Projection error beyond tolerance")
    final, outputs = select(fixed, nms)
    record("relocated", outputs)
    result["fixed_vs_ideal"] = changes(before, final)
    if set(result["arms"]) != set(ARMS):
        raise ValueError("Missing control")
    gc.collect()
    return result, payload


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--seconds", type=int, default=3600)
    p.add_argument("--stream", action="store_true")
    engine.run_pair = run_pair
    engine.run(p.parse_args())
