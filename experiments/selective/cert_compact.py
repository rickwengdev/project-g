"""Response envelopes for the compact 18-channel YOLOv7 student heads.

This branch uses the input model's own already-collapsed convolution rows.
A layout match alone supplies no evidence that a correction should be made.
"""

import json

import numpy as np
from onnx import numpy_helper as nh

from . import cert as c

STRIDES = (8, 16, 32)


def _readouts(m, level):
    g = m.graph
    by_name = {t.name: t for t in g.initializer}
    prod = {name: n for n in g.node for name in n.output}
    prefix = f"head{level}"
    end = prod[g.output[level].name]
    if end.op_type != "Transpose" or next(
        (tuple(a.ints) for a in end.attribute if a.name == "perm"), None
    ) != (0, 1, 3, 4, 2):
        raise ValueError("Unexpected anchor ordering")
    reshape = prod[end.input[0]]
    n = 640 // STRIDES[level]
    if reshape.op_type != "Reshape" or tuple(
        nh.to_array(by_name[reshape.input[1]])
    ) != (1, 3, 6, n, n):
        raise ValueError("Unexpected output lattice")
    head = prod[reshape.input[0]]
    if head.op_type != "Conv" or list(head.input[1:]) != [
        prefix + ".weight",
        prefix + ".bias",
    ]:
        raise ValueError("Expected direct head convolution")
    if any(a.name == "group" and a.i != 1 for a in head.attribute):
        raise ValueError("Mixed convolution groups are not supported")
    if any(a.name == "strides" and tuple(a.ints) != (1, 1) for a in head.attribute):
        raise ValueError("Unexpected final stride")
    act = prod[head.input[0]]
    if act.op_type != "Mul" or len(act.input) != 2:
        raise ValueError("Expected a common SiLU feature")
    x, y = act.input
    if prod[x].op_type == "Sigmoid":
        x, y = y, x
    if prod[y].op_type != "Sigmoid" or list(prod[y].input) != [x]:
        raise ValueError("Unverified activation")
    if sum(head.input[1] in k.input or head.input[2] in k.input for k in g.node) != 1:
        raise ValueError("Cannot independently update a tied head")
    w, b = (
        c._finite(nh.to_array(by_name[name]).astype("d")) for name in head.input[1:]
    )
    if (
        w.ndim != 4
        or w.shape[0] != 18
        or not w.shape[1]
        or w.shape[-2:] != (1, 1)
        or b.shape != (18,)
    ):
        raise ValueError("Expected [18,C,1,1] and [18]")
    for j in range(3):
        a = slice(6 * j, 6 * j + 4)
        s = slice(6 * j + 4, 6 * j + 6)
        unit = c.prior._Y7[level, j] / STRIDES[level]
        yield "anchor", b[a], w[a], b[s], w[s], unit, False


def propose(key, m):
    """Use identical decision thresholds even if a student rejects all six axes."""
    if not isinstance(key, str) or not key:
        raise ValueError("Missing layout identifier")
    if len(m.graph.input) != 1 or len(m.graph.output) != 3:
        raise ValueError("Expected 1->3 compact graph")
    t = np.zeros((3, 5), "d")
    raw = np.zeros_like(t)
    proof = {
        "key": key,
        "version": c.VERSION + "-slim",
        "model_sha256": c._model_id(m),
        "scope": "Synthetic normalized edge risk only, not AP or unknown target boxes.",
        "anchors_px": c.prior._Y7.tolist(),
        "strides": list(STRIDES),
        "levels": [],
        "groups": [],
    }
    levels = []
    for i, stride in enumerate(STRIDES):
        anchors = []
        for j, args in enumerate(_readouts(m, i)):
            r, state = c._affine_profiles(*args)
            anchors.append((j, args[5], r, state))
        levels.append(("anchor", anchors))
        axes = [c._select("y7", levels, [i], j) for j in range(2)]
        for j, decision in enumerate(axes):
            t[i, j] = decision["step"]
            raw[i, j] = decision["raw"]
        proof["groups"].append({"indices": [i], "axes": axes})
        proof["levels"].append(
            {
                "stride": stride,
                "decoder": "anchor",
                "anchors": [row[-1] for row in anchors],
            }
        )
    proof.update(theta=t.tolist(), raw=raw.tolist(), abstain=not bool(t.any()))
    json.dumps(proof, allow_nan=False)
    return t, proof


def unfiltered(key, m):
    return np.asarray(propose(key, m)[1]["raw"], "d")


def verify(key, m, theta, certificate):
    """Verify source binding, all response witnesses and independent gain bounds."""
    try:
        t = np.asarray(theta)
        if (
            t.shape != (3, 5)
            or t.dtype.kind not in "fi"
            or not np.isfinite(t).all()
            or np.any(t[:, 2:] != 0)
            or np.any(abs(t) > c.CAP)
        ):
            return False
        result, ref = propose(key, m)
        if not np.array_equal(t, result):
            return False

        def canonical(a):
            return json.dumps(a, allow_nan=False, sort_keys=True, separators=(",", ":"))

        if canonical(ref) != canonical(certificate):
            return False
        for i, group in enumerate(certificate["groups"]):
            for j, decision in enumerate(group["axes"]):
                values = []
                for trial in decision["trials"]:
                    box = trial["levels"][0]
                    if box["stride"] != STRIDES[i]:
                        return False
                    value = c._corner_minimum(box["intervals"])
                    if abs(value - trial["bound"]) > 1.0e-13:
                        return False
                    values.append(value)
                if decision["accepted"]:
                    if (
                        not values
                        or max(values) <= c.EPS
                        or t[i, j] != decision["trials"][int(np.argmax(values))]["step"]
                    ):
                        return False
                elif t[i, j] != 0 or (values and max(values) > c.EPS):
                    return False
        return True
    except (
        KeyError,
        ValueError,
        TypeError,
        IndexError,
        FloatingPointError,
        AttributeError,
        OverflowError,
    ):
        return False
