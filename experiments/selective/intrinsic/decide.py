"""Frozen scalar risk algebra, usable independently of the Torch extraction job."""

import hashlib
import json
from decimal import Decimal, localcontext
from itertools import product

import numpy as np
from scipy.special import expit, softmax

from .. import cert
from .catalog import HERE
from .heads import STRIDES, anchors, kind, offsets

PLAN = json.loads((HERE / "protocol.json").read_text())
MODES = ("joint", "score", "regression", "grid", "absolute", "channels")
CAP = PLAN["cap"]
THRESHOLD = PLAN["minimum_gain"]
ORIGIN = PLAN["origin_radius_px"]
HALF = PLAN["half_size_radius"]
TOL = PLAN["projection_tolerance"]
BAND = PLAN["relative_weights"]


def canonical(obj):
    return json.dumps(
        obj, sort_keys=True, allow_nan=False, separators=(",", ":")
    ).encode()


def stamp(obj):
    return hashlib.sha256(canonical(obj)).hexdigest()


def decode(k, r, b):
    """Decode in physical input-pixel coordinates, independently of Torch."""
    v = np.asarray(b, dtype="d")
    ref = np.asarray(r["reference"])
    unit = np.asarray(r["unit"])
    style = kind(k)
    if style in ("distance", "dfl"):
        if style == "dfl":
            v = softmax(v.reshape(4, 16), axis=1) @ np.arange(16)
        return ref + 0.5 * (v[2:] - v[:2]) * unit, (v[2:] + v[:2]) * unit
    if style == "anchor":
        p = expit(v)
        return ref + (2 * p[:2] - 1) * r["stride"], unit * (2 * p[2:]) ** 2
    a, b = (0.1, 0.2) if style == "ssd" else (1.0, 1.0)
    return ref + a * unit * v[:2], unit * np.exp(b * v[2:])


def check_ledger(k, rec, scope="development"):
    """Check all data-independent bookkeeping. A true replay also binds the VJPs."""
    cfg = PLAN if scope == "development" else PLAN["heldout_diagnostics"]
    if (
        rec["version"] != PLAN["version"]
        or rec["model"] != k
        or rec["scope"] != scope
        or rec["fields"] != cfg["fields"]
        or rec["cells"] != cfg["cells"]
        or rec["roles"] != PLAN["roles"]
        or rec["protocol_sha256"]
        != hashlib.sha256((HERE / "protocol.json").read_bytes()).hexdigest()
    ):
        raise ValueError("Protocol mismatch")
    indices = sorted(j for group in rec["tied_levels"] for j in group)
    if indices != [0, 1, 2] or any(not g for g in rec["tied_levels"]):
        raise ValueError("Malformed parameter tying")
    rows = rec["records"]
    expected = list(
        product(range(len(cfg["fields"])), range(3), cfg["cells"], range(anchors(k)))
    )
    if (
        len(expected) != len(rows)
        or rec["forwards"] != len(cfg["fields"])
        or rec["vjp"] != 3 * len(rows)
    ):
        raise ValueError("Measurement count")
    for (j, i, (dx, dy), a), r in zip(expected, rows, strict=True):
        half = 40 >> i
        xy = [half + dx, half + dy]
        origin, unit = offsets(k, i, a)
        ref = ((np.asarray(xy) + origin) * STRIDES[i]).tolist()
        if (
            r["cell"] != xy
            or r["field"] != j
            or r["anchor"] != a
            or r["level"] != i
            or r["chart"] != kind(k)
            or r["reference"] != ref
            or r["stride"] != STRIDES[i]
            or not np.array_equal(r["unit"], unit)
            or len(r["influence"]) != 3
            or not np.isfinite(r["log_p"])
        ):
            raise ValueError("Evidence row alignment")
        x, w = decode(k, r, r["raw_box"])
        if not np.allclose(
            np.r_[x, w], np.r_[r["center"], r["size"]], atol=8e-5, rtol=2e-6
        ):
            raise ValueError("Inconsistent decoder")
        for influence in r["influence"]:
            if influence["status"] == "ok":
                if not 0 < influence["energy"] < np.inf:
                    raise ValueError("Zero mass")
                for name in ("center", "absolute_center", "channel_min", "channel_max"):
                    point = np.asarray(influence[name])
                    if point.shape != (2,) or not np.all(
                        (point >= 0.5 - 1e-7) & (point <= 639.5 + 1e-7)
                    ):
                        raise ValueError("Centroid outside the input support")
                if np.any(
                    np.asarray(influence["channel_min"])
                    > np.asarray(influence["center"]) + 1e-8
                ) or np.any(
                    np.asarray(influence["channel_max"])
                    < np.asarray(influence["center"]) - 1e-8
                ):
                    raise ValueError("Channel bounds")
    canonical(rec)


def residual(k, r, axis, mode="joint"):
    """Nominal residual and interval, using pre-correction sensitivity only."""
    x, w = decode(k, r, r["raw_box"])
    if not np.isfinite(x).all() or not np.isfinite(w).all() or min(w) <= 1.0e-6:
        return None
    f = r["influence"][0]
    h = r["influence"][1 + axis]
    used = {"score": [f], "regression": [h], "grid": []}.get(mode, [f, h])
    if any(item["status"] != "ok" for item in used):
        return None
    if mode == "grid":
        centers = [r["reference"][axis]]
    elif mode == "channels":
        centers = [
            item[slot][axis] for item in used for slot in ("channel_min", "channel_max")
        ]
    elif mode in MODES:
        key = "absolute_center" if mode == "absolute" else "center"
        centers = [item[key][axis] for item in used]
    else:
        raise ValueError(mode)
    mean = 0.5 * (min(centers) + max(centers))
    return (
        float((x[axis] - mean) / w[axis]),
        [
            float((x[axis] - max(centers) - ORIGIN) / w[axis]),
            float((x[axis] - min(centers) + ORIGIN) / w[axis]),
        ],
    )


def shift_interval(k, r, axis, step):
    delta = np.zeros(2, dtype="d")
    delta[axis] = step
    b = np.asarray(r["raw_box"], dtype="d")
    z = cert._after(k, kind(k), r["level"], r["anchor"], b[None], delta)[0]
    x, w = decode(k, r, b)
    y, h = decode(k, r, z)
    if not np.isfinite(np.r_[x, w, y, h]).all() or min(w) <= 1e-6 or min(h) <= 1e-6:
        raise ValueError("Invalid width")
    d = (y[axis] - x[axis]) / w[axis]
    dw = 0.5 * (h[axis] / w[axis] - 1)
    return ([float(d - TOL), float(d + TOL)], [float(dw - TOL), float(dw + TOL)])


def gain(E, D, S):
    q = min(-2 * e * d - d * d for e, d in product(E, D))
    h = max(s * s + 2 * HALF * abs(s) for s in S)
    return q - h


def corners(E, D, S):
    # Squared-loss differences can cancel at subpixel proposals. Evaluate the
    # original loss at high precision using the exact stored binary endpoints.
    with localcontext() as ctx:
        ctx.prec = 70
        bounds = [
            [Decimal.from_float(float(x)) for x in endpoint]
            for endpoint in (E, D, S, (-HALF, HALF))
        ]
        return float(min(
            e * e + v * v - (e + d) ** 2 - (v + s) ** 2
            for e, d, s, v in product(*bounds)
        ))


def worst(values):
    """A minimizer upweights a prefix of the sorted individual risks."""
    a, b = BAND
    v = np.sort(np.asarray(values, "d"))
    if not len(v) or not np.isfinite(v).all():
        raise ValueError("Invalid gains")
    prefix = np.r_[0.0, np.cumsum(v)]
    options = (a * v.sum() + (b - a) * prefix) / (
        a * len(v) + (b - a) * np.arange(len(prefix))
    )
    i = int(np.argmin(options))
    return float(options[i]), i


def worst_root_check(values, bound):
    """Zero of min_omega sum(omega_i * (g_i - candidate))."""
    a, b = BAND
    diff = np.asarray(values, "d") - bound
    return abs(np.minimum(a * diff, b * diff).mean()) <= 2e-12 * (1 + abs(bound))


def assess(k, batches, axis, step, independent=False):
    strata = []
    for i, items in batches.items():
        values = []
        for r, (_, E) in items:
            D, S = shift_interval(k, r, axis, step)
            g = gain(E, D, S)
            if independent and not np.isclose(
                g, corners(E, D, S), atol=2e-11, rtol=1e-10
            ):
                raise ValueError("Corner mismatch")
            values.append(g)
        bound, prefix = worst(values)
        if independent and not worst_root_check(values, bound):
            raise ValueError("Mixture mismatch")
        strata.append(
            {
                "level": i,
                "minimum": min(values),
                "mean": float(np.mean(values)),
                "bound": bound,
                "upweight_count": prefix,
                "count": len(values),
                "nonpositive": sum(g <= 0 for g in values),
            }
        )
    return {
        "step": step,
        "bound": min(q["bound"] for q in strata),
        "minimum": min(q["minimum"] for q in strata),
        "levels": strata,
    }


def decide_axis(k, records, group, axis, mode="joint", independent=False):
    batches = {i: [] for i in group}
    invalid = 0
    for r in records:
        if r["level"] not in batches:
            continue
        result = residual(k, r, axis, mode)
        if result is None:
            invalid += 1
        else:
            batches[r["level"]].append((r, result))
    errors = [e[0] for items in batches.values() for _, e in items]
    raw = float(np.clip(-np.mean(errors), -CAP, CAP)) if errors else 0.0
    row = {
        "axis": axis,
        "raw": raw,
        "step": 0.0,
        "invalid": invalid,
        "valid": len(errors),
        "trials": [],
    }
    if invalid or any(not items for items in batches.values()):
        row["reason"] = "incomplete_or_degenerate"
    elif abs(raw) < 1.0e-12:
        row["reason"] = "zero_proposal"
    else:
        trials = [
            assess(k, batches, axis, raw * f, independent) for f in PLAN["fractions"]
        ]
        row["trials"] = trials
        best = max(trials, key=lambda r: r["bound"])
        if best["bound"] > THRESHOLD:
            row.update(
                reason="supported_synthetic_gain",
                step=best["step"],
                bound=best["bound"],
                minimum=best["minimum"],
            )
        else:
            row["reason"] = "insufficient_bound"
    return row


def decide(k, rec, mode="joint", independent=False):
    if mode not in MODES:
        raise ValueError(mode)
    check_ledger(k, rec)
    t = np.zeros((3, 5), dtype="d")
    raw = np.zeros_like(t)
    groups = []
    for group in rec["tied_levels"]:
        axes = [
            decide_axis(k, rec["records"], group, axis, mode, independent)
            for axis in (0, 1)
        ]
        for j, d in enumerate(axes):
            t[group, j] = d["step"]
            raw[group, j] = d["raw"]
        groups.append({"levels": group, "axes": axes})
    proof = {
        "version": PLAN["version"],
        "model": k,
        "mode": mode,
        "scope": PLAN["scope"],
        "evidence_sha256": stamp(rec),
        "graph_sha256": rec["graph_sha256"],
        "protocol_sha256": rec["protocol_sha256"],
        "forwards": rec["forwards"],
        "vjp": rec["vjp"],
        "groups": groups,
        "theta": t.tolist(),
        "raw": raw.tolist(),
        "abstain": not bool(t.any()),
    }
    return t, proof


def verify_evidence(k, rec, t, proof):
    """Decision audit on an existing ledger. Does not authenticate the ledger itself."""
    try:
        expected, reference = decide(k, rec, proof["mode"], independent=True)
        return (
            np.asarray(t).dtype.kind in "fi"
            and np.array_equal(t, expected)
            and canonical(proof) == canonical(reference)
        )
    except (ValueError, TypeError, KeyError, IndexError, ArithmeticError):
        return False


def propose(k, m):
    """Full offline replay from a single source model. Requires CPU PyTorch."""
    from .capture import capture, setup

    setup()
    ledger = capture(k, m)
    t, proof = decide(k, ledger)
    return t, dict(proof, evidence=ledger)


def verify(k, m, t, proof):
    """Recompute every input VJP before checking the numerical decision."""
    from .capture import capture, setup

    try:
        setup()
        if (
            hashlib.sha256(m.SerializeToString(deterministic=True)).hexdigest()
            != proof["graph_sha256"]
        ):
            return False
        if proof["mode"] != "joint":
            return False
        supplied = dict(proof)
        evidence = supplied.pop("evidence")
        measured = capture(k, m)
        return canonical(measured) == canonical(evidence) and verify_evidence(
            k, evidence, t, supplied
        )
    except (ValueError, TypeError, KeyError, IndexError, ArithmeticError):
        return False
