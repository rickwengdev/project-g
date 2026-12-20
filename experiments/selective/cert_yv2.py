"""The locked response-envelope rule with the YOLO-FaceV2 4/8/16 lattice.

No images, labels, previously inferred correction or calibration split. The
three native anchor tables and the projection come from the verified decoder.
"""

import json

import numpy as np
from onnx import numpy_helper as nh

from . import cert
from .frontier import yv2


def _readouts(m, i):
    params = {v.name: v for v in m.graph.initializer}
    prefix = f"model.34.m.{i}"
    (node,) = [
        n
        for n in m.graph.node
        if n.op_type == "Conv" and n.input[1] == prefix + ".weight"
    ]
    if len(node.input) != 3 or node.input[2] != prefix + ".bias":
        raise ValueError("Missing affine bias")
    w, b = (nh.to_array(params[k]).astype("d") for k in node.input[1:])
    if w.ndim != 4 or w.shape[0] != 18 or w.shape[-2:] != (1, 1) or b.shape != (18,):
        raise ValueError("Unexpected 6-column anchor layout")
    cert._finite(w)
    cert._finite(b)
    for a in range(3):
        r = slice(6 * a, 6 * a + 4)
        s = slice(6 * a + 4, 6 * a + 6)
        unit = yv2.ANCHORS[i, a].astype("d") / float(yv2.STRIDES[i])
        yield "anchor", b[r], w[r], b[s], w[s], unit, False


def _project(i, j, r, d):
    t = np.zeros((3, 5), "d")
    t[i, :2] = d
    mat, bias = yv2._affine(t.tobytes())
    return r @ mat[i, j, :4, :4].T + bias[i, j, :4]


def _interval(i, j, r, unit, axis, step):
    delta = np.zeros(2)
    delta[axis] = step
    c, w = cert._coords("anchor", r, unit)
    d, h = cert._coords("anchor", _project(i, j, r, delta), unit)
    if not np.isfinite(d).all() or not np.isfinite(h).all() or h.min() <= 1.0e-6:
        raise ValueError("Invalid projected box")
    values = [
        c[:, axis] / w[:, axis],
        (d[:, axis] - c[:, axis]) / w[:, axis],
        0.5 * (h[:, axis] / w[:, axis] - 1),
    ]
    return [
        [float(v.min() - tol), float(v.max() + tol)]
        for v, tol in zip(values, [cert.ORIGIN_TOL, 3.0e-6, 3.0e-6], strict=True)
    ]


def _axis(i, vertices, axis):
    offsets = []
    for args, r, _ in vertices:
        if r is not None:
            center, size = cert._coords("anchor", r, args[5])
            offsets.append(np.mean(center[:, axis] / size[:, axis]))
    raw = (
        float(np.clip(-0.5 * np.mean(offsets), -cert.CAP, cert.CAP)) if offsets else 0.0
    )
    entry = {
        "axis": "xy"[axis],
        "raw": raw,
        "step": 0.0,
        "accepted": False,
        "trials": [],
    }
    if not offsets:
        entry["reason"] = "no_defined_geometry"
    elif any(meta["status"] != "ok" for _, _, meta in vertices):
        entry["reason"] = "reference_not_covered"
    elif abs(raw) < 1.0e-12:
        entry["reason"] = "zero_center_proposal"
    else:
        for f in cert.FRACTIONS:
            candidate = raw * f
            limits = [
                _interval(i, j, r, args[5], axis, candidate)
                for j, (args, r, _) in enumerate(vertices)
            ]
            gains = [cert._gain(a) for a in limits]
            bound, weights = cert._bound(gains)
            level = {
                "stride": int(yv2.STRIDES[i]),
                "intervals": limits,
                "minima": gains,
                "worst_weights": weights,
                "bound": bound,
            }
            entry["trials"].append(
                {"step": candidate, "levels": [level], "bound": bound}
            )
        best = max(entry["trials"], key=lambda q: q["bound"])
        if best["bound"] > cert.EPS:
            entry.update(
                reason="positive_worst_case_decrease", accepted=True, step=best["step"]
            )
        else:
            entry["reason"] = "insufficient_worst_case_decrease"
    return entry


def propose(key, m):
    """Deterministic rule for a structurally compatible release graph."""
    if key not in yv2.KEYS:
        raise KeyError(key)
    yv2.check_layout(m)
    t = np.zeros((3, 5), "d")
    raw = t.copy()
    proof = {
        "version": cert.VERSION + "-yv2",
        "key": key,
        "model_sha256": cert._model_id(m),
        "scope": "Synthetic normalized edge risk only, not AP or unknown target boxes.",
        "anchors_px": yv2.ANCHORS.tolist(),
        "strides": yv2.STRIDES.astype(int).tolist(),
        "levels": [],
        "groups": [],
    }
    for i, stride in enumerate(yv2.STRIDES):
        vertices = [(args, *cert._affine_profiles(*args)) for args in _readouts(m, i)]
        axes = [_axis(i, vertices, j) for j in range(2)]
        for j, e in enumerate(axes):
            t[i, j], raw[i, j] = e["step"], e["raw"]
        proof["groups"].append({"indices": [i], "axes": axes})
        proof["levels"].append(
            {
                "stride": int(stride),
                "decoder": "anchor",
                "anchors": [row[-1] for row in vertices],
            }
        )
    proof.update(theta=t.tolist(), raw=raw.tolist(), abstain=not bool(t.any()))
    json.dumps(proof, allow_nan=False)
    return t, proof


def unfiltered(key, m):
    return np.asarray(propose(key, m)[1]["raw"], "d")


def verify(key, m, theta, certificate):
    """Reconstruct the response set, then check every corner and accepted step."""
    try:
        t = np.asarray(theta)
        if (
            t.shape != (3, 5)
            or t.dtype.kind not in "fi"
            or not np.isfinite(t).all()
            or np.any(t[:, 2:] != 0)
            or np.any(abs(t) > cert.CAP)
        ):
            return False
        expected, ref = propose(key, m)
        if not np.array_equal(t, expected):
            return False

        def dumps(obj):
            return json.dumps(
                obj, allow_nan=False, sort_keys=True, separators=(",", ":")
            )

        if dumps(ref) != dumps(certificate):
            return False
        for i, group in enumerate(certificate["groups"]):
            for j, axis in enumerate(group["axes"]):
                bounds = []
                for trial in axis["trials"]:
                    record = trial["levels"][0]
                    b = cert._corner_minimum(record["intervals"])
                    if (
                        record["stride"] != yv2.STRIDES[i]
                        or abs(b - trial["bound"]) > 1.0e-13
                    ):
                        return False
                    bounds.append(b)
                if axis["accepted"]:
                    if (
                        not bounds
                        or max(bounds) <= cert.EPS
                        or t[i, j] != axis["trials"][int(np.argmax(bounds))]["step"]
                    ):
                        return False
                elif t[i, j] != 0 or (bounds and max(bounds) > cert.EPS):
                    return False
        return True
    except (
        ValueError,
        AssertionError,
        IndexError,
        KeyError,
        AttributeError,
        TypeError,
        FloatingPointError,
        OverflowError,
    ):
        return False
