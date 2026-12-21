"""Decoder-level and original/compiled graph checks on the same math fields."""

import argparse
import gc
import hashlib
import json
import tempfile
from pathlib import Path

import numpy as np
import onnx
import onnxruntime as ort

from .. import cert, models
from .catalog import OUT, WORK, registry, source
from .decide import THRESHOLD, TOL, decode, gain, residual, worst
from .export import write
from .heads import field, kind, outputs
from .structural import structural


def _digest(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def _map(k, items):
    """Geometry-only replay. A fixed passing score bypasses suppression code."""
    packed = []
    for r in items:
        i, a = r["level"], r["anchor"]
        b = r["raw_box"]
        x, w = decode(k, r, b)
        geom = [*(x - 0.5 * w), *w, 0.75, i]
        if kind(k) == "anchor":
            row = [i, a, *r["cell"], 1, 0, 0, *b, 4, 4]
        elif kind(k) == "distance":
            row = [*geom, a] if k.startswith("scrfd") else geom
        elif kind(k) == "dfl":
            row = [*geom, r["stride"], *b]
        else:
            row = [i, *r["reference"], *r["unit"], *b, 0.75, 1.0]
        packed.append(row)
    return np.asarray(packed, dtype="f")


def _estimate(k, r, t):
    i, a = r["level"], r["anchor"]
    z = cert._after(k, kind(k), i, a, np.asarray([r["raw_box"]], "d"), t[i, :2])[0]
    x, w = decode(k, r, z)
    return np.r_[x - 0.5 * w, w]


def replay(k, rec, t):
    records = rec["records"]
    rows = _map(k, records)
    predicted = np.stack([_estimate(k, r, t) for r in records])
    result = models.replay(k, rows, t)
    if len(result) != len(records):
        raise ValueError("Replay dropped a synthetic row")
    actual = result[:, :4].astype("d")
    ok = np.allclose(actual, predicted, rtol=5e-6, atol=2e-4)
    if not ok:
        raise ValueError((k, np.abs(actual - predicted).max()))
    return {"rows": len(actual), "max_abs": float(np.abs(actual - predicted).max())}


def _extract(k, r, outputs):
    x, y = r["cell"]
    a = r["anchor"]
    if kind(k) == "anchor":
        raw = outputs[0][0, a, y, x]
        return raw[:4].astype("d"), raw[4:].astype("d")
    geom, *score = [a[0, :, y, x].astype("d") for a in outputs]
    if k == "yunet":
        return geom, np.concatenate(score)
    if k == "retina50":
        return geom[4 * a : 4 * a + 4], score[0][2 * a : 2 * a + 2]
    if kind(k) == "dfl":
        return geom, score[0]
    return geom[4 * a : 4 * a + 4], score[0][a : a + 1]


def model_fields(k, path, rec):
    m = onnx.load(path, load_external_data=False)
    taps = outputs(k, m)
    names = list(dict.fromkeys(name for level in taps for name in level))
    native = {v.name for v in m.graph.output}
    for name in names:
        if name not in native:
            m.graph.output.append(
                onnx.helper.make_tensor_value_info(name, onnx.TensorProto.FLOAT, None)
            )
    opts = ort.SessionOptions()
    opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_DISABLE_ALL
    opts.intra_op_num_threads = opts.inter_op_num_threads = 1
    opts.log_severity_level = 3
    feed = m.graph.input[0].name
    runner = ort.InferenceSession(
        m.SerializeToString(), sess_options=opts, providers=["CPUExecutionProvider"]
    )
    del m
    rows = []
    for j, sig in enumerate(rec["fields"]):
        x = field(k, *sig)
        out = dict(zip(names, runner.run(names, {feed: x}), strict=True))
        for r in rec["records"]:
            if r["field"] == j:
                rows.append(_extract(k, r, [out[v] for v in taps[r["level"]]]))
    del runner
    return rows


def contract(path):
    m = onnx.load(path, load_external_data=False)
    onnx.checker.check_model(m)
    g = m.graph
    layout = {
        "node": [hashlib.sha256(n.SerializeToString()).hexdigest() for n in g.node],
        "io": [o.SerializeToString().hex() for v in [g.input, g.output] for o in v],
        "slots": [(t.name, t.data_type, list(t.dims)) for t in g.initializer],
    }
    tensors = {
        t.name: hashlib.sha256(t.SerializeToString()).hexdigest() for t in g.initializer
    }
    return layout, tensors


def folded(k, rec, t):
    orig = source(k)
    if _digest(orig) != registry()[k]["sha256"]:
        raise ValueError("Source drift")
    with tempfile.TemporaryDirectory(dir=WORK) as d:
        path = models.compiled(k, t, Path(d) / "updated.onnx")
        info = {
            "sha256": _digest(path),
            "math_forwards": 0,
            "changed_tensors": [],
            "identity": _digest(path) == _digest(orig),
        }
        if not t.any():
            if not info["identity"]:
                raise ValueError("Not a no-op")
            return info
        layout, a = contract(orig)
        after, b = contract(path)
        if layout != after:
            raise ValueError("Topology drift")
        info["changed_tensors"] = sorted(n for n in a if a[n] != b[n])
        if not info["changed_tensors"]:
            raise ValueError("No updates")
        p = model_fields(k, orig, rec)
        q = model_fields(k, path, rec)
    info["math_forwards"] = 2 * len(rec["fields"])
    trials = []
    max_score = 0.0
    max_scale_drift = 0.0
    for group in rec["tied_levels"]:
        for axis in (0, 1):
            if t[group[0], axis] == 0:
                continue
            minima = []
            max_diff = 0.0
            excess = 0.0
            for lv in group:
                gains = []
                for r, (raw, s), (new, z) in zip(rec["records"], p, q, strict=True):
                    if r["level"] != lv:
                        continue
                    max_score = max(max_score, float(abs(s - z).max()))
                    x, w = decode(k, r, raw)
                    y, h = decode(k, r, new)
                    if min(w) <= 0 or min(h) <= 0:
                        raise ValueError("Degenerate deployed box")
                    actual = np.array(
                        [(y[axis] - x[axis]) / w[axis], 0.5 * (h[axis] / w[axis] - 1)]
                    )
                    ref = decode(k, r, r["raw_box"])
                    after = _estimate(k, r, t)
                    mid = after[:2] + after[2:] * 0.5
                    desired = np.array(
                        [
                            (mid[axis] - ref[0][axis]) / ref[1][axis],
                            0.5 * (after[axis + 2] / ref[1][axis] - 1),
                        ]
                    )
                    err = float(abs(actual - desired).max())
                    max_diff = max(max_diff, err)
                    max_scale_drift = max(max_scale_drift, abs(float(actual[1])))
                    _, interval = residual(k, r, axis)
                    # The target remains the pre-fold input sensitivity centroid.
                    lo, hi = interval
                    actual_E = [
                        (x[axis] - ref[0][axis] + v * ref[1][axis]) / w[axis]
                        for v in [lo, hi]
                    ]
                    gains.append(gain(actual_E, [actual[0]], [actual[1]]))
                    excess = max(excess, err - TOL, 0.0)
                minima.append(worst(gains)[0])
            trials.append(
                {
                    "levels": group,
                    "axis": axis,
                    "minimum_measured_bound": min(minima),
                    "max_normalized_motion_error": max_diff,
                    "outside_motion_tolerance": excess,
                    "passed": bool(min(minima) > THRESHOLD and excess == 0.0),
                }
            )
    if max_score != 0:
        raise ValueError("Changed class response")
    info.update(score_error=max_score, max_half_size_drift=max_scale_drift, axes=trials)
    return info


def check(k, matrices, rec):
    m = onnx.load(source(k), load_external_data=False)
    structural_raw, probe = structural(k, m)
    del m
    arms = {
        tag: np.asarray(matrices[tag], "d")
        for tag in ["raw", "theta", "pixel_safe", "strict"]
    }
    arms["kernel_only"] = structural_raw
    for tag, control in matrices["controls"].items():
        if tag == "joint":
            continue
        arms[tag] = np.asarray(control["filtered"], "d")
        arms[tag + "_raw"] = np.asarray(control["unfiltered"], "d")
    replay_checks = {tag: replay(k, rec, t) for tag, t in arms.items()}
    disposition = folded(k, rec, arms["pixel_safe"])
    return {"kernel": probe, "replay": replay_checks, "folded": disposition}


def audit(only=None):
    models_ = json.loads((OUT / "weights.json").read_text())["models"]
    ledgers = json.loads((OUT / "evidence.json").read_text())
    rows = {}
    for k in only or models_:
        item = check(k, models_[k], ledgers[k])
        rows[k] = item
        print(
            k,
            len(item["folded"].get("axes", [])),
            max(t["max_abs"] for t in item["replay"].values()),
            flush=True,
        )
        gc.collect()
    if only:
        return rows
    trials = [v for record in rows.values() for v in record["folded"].get("axes", [])]
    summary = {
        "models": len(rows),
        "extra_ort_forwards": sum(r["folded"]["math_forwards"] for r in rows.values()),
        "arms": len(next(iter(rows.values()))["replay"]),
        "replay_rows": sum(
            c["rows"] for r in rows.values() for c in r["replay"].values()
        ),
        "max_replay_coordinate_error_px": max(
            c["max_abs"] for r in rows.values() for c in r["replay"].values()
        ),
        "tested_axes": len(trials),
        "verified_axes": sum(v["passed"] for v in trials),
        "max_normalized_motion_error": max(
            (v["max_normalized_motion_error"] for v in trials), default=None
        ),
        "verified_minimum_bound": min(
            (v["minimum_measured_bound"] for v in trials if v["passed"]), default=None
        ),
    }
    write(OUT / "projection.json", {"summary": summary, "models": rows})
    print(summary)
    return rows


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("keys", nargs="*")
    audit(p.parse_args().keys)
