"""Weight-only 17-bin extension of the fixed response-envelope-2 rule.

Same head cut, constant-field rays, uncertainty radii, tolerances, four
candidate fractions and abstention threshold. All decisions precede scoring.
"""

from __future__ import annotations

import hashlib
import json

import numpy as np
from scipy.special import expit, softmax

from experiments.selective import cert

from . import models as m


def chains(model, i):
    """Trace the two actual 3x3-SiLU-1x1 branches back to their shared stem."""
    g = model.graph
    prod = {name: n for n in g.node for name in n.output}
    params = {v.name: v for v in g.initializer}
    conv = {n.input[1]: n for n in g.node if n.op_type == "Conv"}
    taps = []
    edges = []
    for branch in ("reg", "cls"):
        end = conv[f"detect.{branch}_preds.{i}.weight"]
        begin = conv[f"detect.{branch}_convs.{i}.conv.weight"]
        gate = prod[end.input[0]]
        if gate.op_type != "Mul" or begin.output[0] not in gate.input:
            raise ValueError("Missing branch activation")
        (sig,) = [prod[name] for name in gate.input if name != begin.output[0]]
        if sig.op_type != "Sigmoid" or sig.input[0] != begin.output[0]:
            raise ValueError("Expected SiLU")
        chain = cert._chain(end, prod, params, limit=2)
        if len(chain) != 2:
            raise ValueError("Incompatible readout depth")
        taps.append(begin.input[0])
        edges.append(chain)
    if taps[0] != taps[1]:
        raise ValueError("The branches have no common feature cut")
    geom, score = edges
    w, b, norm = geom[-1]
    if w.shape[0] != 78 or len(score[-1][1]) != 1:
        raise ValueError("Unexpected output width")
    geom[-1] = (w[: m.NREG], b[: m.NREG], norm)
    return taps[0], geom, score


def expectation(x, r):
    """Exact extrema over a product of 17 logit intervals per edge."""
    if x.shape != r.shape or x.ndim != 2 or x.shape[1] != m.NREG or np.any(r < 0):
        raise ValueError("Invalid DFL intervals")
    lo, hi = (x - r).reshape(-1, 4, m.BINS), (x + r).reshape(-1, 4, m.BINS)
    if not np.isfinite([lo, hi]).all() or np.max(hi - lo.min(2, keepdims=True)) > 500:
        raise ValueError("Ill-conditioned DFL logits")
    prefix = np.arange(m.BINS + 1)[:, None] > np.arange(m.BINS)
    low = softmax(np.where(prefix, hi[:, :, None, :], lo[:, :, None, :]), axis=3) @ m.K
    high = softmax(np.where(prefix, lo[:, :, None, :], hi[:, :, None, :]), axis=3) @ m.K
    return low.min(2), high.max(2)


def coords(raw):
    edges = softmax(raw.reshape(-1, 4, m.BINS), axis=2) @ m.K
    return cert._coords("distance", edges, None)


def references(model, i):
    cut, geom, score = chains(model, i)
    if np.all(score[-1][0] <= 0):
        upper = float(expit(score[-1][1][0] - score[-1][0].sum() / np.e))
        if upper < min(cert.TARGETS):
            return None, {
                "status": "excluded_by_score_bound",
                "upper": upper,
                "cut": cut,
            }
    norm = np.sqrt(score[0][2] + geom[0][2])
    refs = [
        hit for power in cert.POWERS for hit in cert._directions(score, norm, power)
    ]
    total = len(cert.POWERS) * len(cert.TARGETS)
    meta = {
        "cut": cut,
        "channels": len(norm),
        "branch_depth": [len(geom), len(score)],
        "total": total,
        "hits": 0,
        "solver_hits": len(refs),
    }
    if not refs:
        return None, dict(meta, status="no_verified_crossing")
    x = np.vstack([v for v, _ in refs])
    targets = np.array([t for _, t in refs])

    def centered(v):
        unit = v.reshape(4, m.BINS, *v.shape[1:])
        unit = unit - unit[:, :1]
        return (unit - unit.mean(1, keepdims=True)).reshape(v.shape)

    w, b, n = geom[-1]
    geom = geom[:-1] + [(centered(w), centered(b), n)]
    raw = cert._dc(x, geom)
    center, width = coords(raw)
    if width.min() < 1e-6:
        return None, dict(meta, status="degenerate_extent")
    inv = np.divide(1.0, norm, out=np.zeros_like(norm), where=norm > 0)
    for r in (1e-2, 1e-3, 1e-4, 1e-5, 1e-6, 1e-7, 1e-8):
        floor = expit(cert._ibp(x, r * inv, score)[0][:, 0])
        if not (floor >= targets).all():
            continue
        low, high = cert._ibp(x, r * inv, geom)
        radius = np.maximum(raw - low, high - raw).clip(0)
        dl, du = expectation(raw, radius)
        spread = ((du - dl) / np.tile(width, (1, 2))).max()
        if spread > 0.0015:
            continue
        error = center / width
        return np.stack((raw, radius), axis=1), dict(
            meta,
            status="ok" if len(refs) == total else "incomplete_reference",
            hits=len(refs),
            minimum_probability=float(floor.min()),
            feature_radius=r,
            max_relative_edge_spread=float(spread),
            minimum_margin=float((floor - targets).min()),
            center_range=np.column_stack((error.min(0), error.max(0))).tolist(),
            hidden_sha256=hashlib.sha256(np.ascontiguousarray(x).tobytes()).hexdigest(),
        )
    return None, dict(meta, status="interval_too_wide")


def interval(data, axis, step):
    raw, rad = data[:, 0], data[:, 1]
    t = m.ZERO.copy()
    t[0, axis] = step
    mat, off = m._projection(t.tobytes())[0]

    def bounds(lo, hi):
        i, j = axis, axis + 2
        return (
            0.5 * (lo[:, j] - hi[:, i]),
            0.5 * (hi[:, j] - lo[:, i]),
            lo[:, i] + lo[:, j],
            hi[:, i] + hi[:, j],
        )

    cl, ch, wl, wh = bounds(*expectation(raw, rad))
    dl, dh, sl, sh = bounds(*expectation(raw @ mat.T + off, rad @ np.abs(mat).T))
    if min(wl.min(), sl.min()) <= 1e-6:
        raise ValueError("Invalid box interval")

    def ratio(lo, hi, tol):
        v = np.r_[lo / wl, lo / wh, hi / wl, hi / wh]
        return [float(v.min() - tol), float(v.max() + tol)]

    return [
        ratio(cl, ch, cert.ORIGIN_TOL),
        ratio(dl - ch, dh - cl, 3e-6),
        [
            0.5 * float((sl / wh).min() - 1) - 3e-6,
            0.5 * float((sh / wl).max() - 1) + 3e-6,
        ],
    ]


def choose(level, data, meta, axis):
    raw = 0.0
    if data is not None:
        c, w = coords(data[:, 0])
        raw = float(
            np.clip(-0.5 * np.mean(c[:, axis] / w[:, axis]), -cert.CAP, cert.CAP)
        )
    out = {"axis": "xy"[axis], "raw": raw, "step": 0.0, "accepted": False, "trials": []}
    if data is None:
        out["reason"] = "no_defined_geometry"
    elif meta["status"] != "ok":
        out["reason"] = "reference_not_covered"
    elif abs(raw) < 1e-12:
        out["reason"] = "zero_center_proposal"
    else:
        for factor in cert.FRACTIONS:
            step = raw * factor
            ranges = [interval(data, axis, step)]
            gains = [cert._gain(r) for r in ranges]
            value, witness = cert._bound(gains)
            row = {
                "stride": 8 << level,
                "intervals": ranges,
                "minima": gains,
                "worst_weights": witness,
                "bound": value,
            }
            out["trials"].append({"step": step, "levels": [row], "bound": value})
        best = max(out["trials"], key=lambda v: v["bound"])
        if best["bound"] > cert.EPS:
            out.update(
                reason="positive_worst_case_decrease", accepted=True, step=best["step"]
            )
        else:
            out["reason"] = "insufficient_worst_case_decrease"
    return out


def propose(k, model):
    """Response certificate. There is no input for responses, peers, photos or labels."""
    m.family(k)
    identity = cert._model_id(model)
    if identity != m.SHA[k]:
        raise ValueError("Expected the original 17-bin graph")
    m.layout(k, model)
    t = m.ZERO.copy()
    raw = m.ZERO.copy()
    proof = {
        "version": cert.VERSION + "-meituan17",
        "model_sha256": identity,
        "key": k,
        "scope": "Normalized edge risk only on the specified response envelopes. No AP guarantee.",
        "levels": [],
        "groups": [],
    }
    for i in range(3):
        data, meta = references(model, i)
        axes = [choose(i, data, meta, j) for j in (0, 1)]
        for j, row in enumerate(axes):
            t[i, j] = row["step"]
            raw[i, j] = row["raw"]
        proof["groups"].append({"indices": [i], "axes": axes})
        proof["levels"].append(
            {"stride": 8 << i, "decoder": "dfl17", "anchors": [meta]}
        )
    proof.update(theta=t.tolist(), raw=raw.tolist(), abstain=not bool(t.any()))
    json.dumps(proof, allow_nan=False)
    return t, proof


def verify(k, model, theta, proof):
    """Rebuild all witnesses, then enumerate the independent risk corners."""
    try:
        t = np.asarray(theta)
        if (
            t.shape != (3, 5)
            or t.dtype.kind not in "fi"
            or not np.isfinite(t).all()
            or t[:, 2:].any()
            or (np.abs(t) > cert.CAP).any()
        ):
            return False
        expected, reference = propose(k, model)

        def encode(x):
            return json.dumps(x, sort_keys=True, allow_nan=False, separators=(",", ":"))

        if not np.array_equal(expected, t) or encode(reference) != encode(proof):
            return False
        for i, g in enumerate(proof["groups"]):
            for j, a in enumerate(g["axes"]):
                corners = []
                for trial in a["trials"]:
                    row = trial["levels"][0]
                    exact = cert._corner_minimum(row["intervals"])
                    if row["stride"] != 8 << i or abs(exact - trial["bound"]) > 1.0e-13:
                        return False
                    corners.append(exact)
                accept = bool(corners and max(corners) > cert.EPS)
                step = a["trials"][int(np.argmax(corners))]["step"] if accept else 0.0
                if accept != a["accepted"] or step != t[i, j]:
                    return False
        return True
    except (
        KeyError,
        TypeError,
        ValueError,
        ArithmeticError,
        IndexError,
        AssertionError,
        AttributeError,
    ):
        return False
