"""Identify a two-axis centre correction in the image axes from a detector alone.

In any view v write c_v for its observed centre, D_v=diag(w_v,h_v).
If corrected centres refer to the same equivariant point and the normalized
correction u is constant over the four views, then
    (R_v D_0 - D_v) u = (c_v-o) - R_v(c_0-o).
Subtract the two signed x equations to cancel every term even in angle,
then substitute the x correction from the mirror equation. A uniform
translation would instead supply a rank-zero system if the sizes match.
No eye landmarks, reference centres, peer models or annotation files.
"""

import json
import sys
from time import sleep

import numpy as np

from experiments.l4.common import ZERO

from .. import peers
from ..common import digest, save
from ..transport import law, shift
from . import observe

STEPS = (1.0, 0.50, 0.25, 0.125)
BAND = 1.15
CENTER = 0.001
EXTENT = 0.030
MAX_MOVE = 0.080
FLOOR = 1.0e-7
ORIGINS = (319.5, 320.0)
PARTS = (0, 1, 2)
MIN_FRAMES = 8
MIN_MATCHES = 20
MIN_PER_ANGLE = 3


def identify(boxes, angles, origin):
    """Positive means move right/down, as fractions of the source w/h."""
    b = np.asarray(boxes, "d")
    a = np.deg2rad(np.asarray(angles, "d"))
    if (
        b.shape != (len(a), 4, 6)
        or not np.isfinite(b).all()
        or not np.isfinite(a).all()
        or (b[:, :, 2:4] <= 0).any()
        or (np.sin(a) < 0.2).any()
        or not 319.5 <= origin <= 320
    ):
        raise ValueError("Bad orientation probes")
    centers = b[:, :, :2] + b[:, :, 2:4] / 2 - origin
    w = b[:, :, 2]
    h = b[:, :, 3]
    x = -(centers[:, 0, 0] + centers[:, 1, 0]) / (w[:, 0] + w[:, 1])
    diff = centers[:, 2, 0] - centers[:, 3, 0] + (w[:, 2] - w[:, 3]) * x
    y = (-centers[:, 0, 1] - diff / (2 * np.sin(a))) / h[:, 0]
    return np.column_stack((x, y))


def inconsistent(boxes, angles, origin, u):
    """Over-identification residual on equations unused by the explicit inverse."""
    p = boxes[:, :, :2] + (0.5 + u[:, None, :]) * boxes[:, :, 2:4] - origin
    a = np.deg2rad(angles)
    c, s = np.cos(a), np.sin(a)
    x, y = p[:, 0].T
    w, h = boxes[:, 0, 2:4].T
    return np.column_stack(
        (
            (p[:, 1, 1] - y) / h,
            (p[:, 2, 0] + p[:, 3, 0] - 2 * c * x) / (2 * w),
            (p[:, 2, 1] - p[:, 3, 1] - 2 * s * x) / (2 * h),
            (p[:, 2, 1] + p[:, 3, 1] - 2 * c * y) / (2 * h),
        )
    )


def fractions(z):
    endpoints = np.stack([identify(z["boxes"], z["angle"], o) for o in ORIGINS])
    return endpoints.min(0), endpoints.max(0)


def evidence(k, z, step, j):
    """Verify worst-case finite risk using exact target-head projection.

    Includes uncertainty for per-image weights, per-detection centre,
    half-extent and pixel-origin convention. The shift hypothesis can
    fail outside this finite ambiguity set. This guard never implies AP.
    """
    p = shift.replay(k, z["raw"])
    q = shift.replay(k, z["raw"], step)
    if len(p) != len(z["frame"]) or not np.array_equal(p[:, 4:], q[:, 4:]):
        raise ValueError("Lost row or changed rank")
    move = peers.motion(p, q)[:, [j, 2 + j]]
    low, high = fractions(z)
    tol = np.full(len(low), EXTENT)
    values = peers.risk(
        move,
        np.column_stack([low[:, j] - CENTER, -tol]),
        np.column_stack([high[:, j] + CENTER, tol]),
    )
    per = peers.reduce_frame(values, z["frame"])
    bound, pivot = peers.lower(per, BAND)
    if abs(bound - peers.independent(per, BAND)) > 1e-11:
        raise ArithmeticError("Interval check")
    strata = []
    for angle in observe.ANGLES:
        flag = z["angle"] == angle
        strata.append(float(peers.reduce_frame(values[flag], z["frame"][flag]).mean()))
    peak = float(abs(move).max())
    return {
        "worst": bound,
        "peak": peak,
        "pivot": pivot,
        "angle_means": strata,
        "frames": per.tolist(),
        "pass": bool(peak <= MAX_MOVE and bound > FLOOR and min(strata) > 0),
    }


def enough(z):
    ids = z["frame"]
    return (
        len(ids) >= MIN_MATCHES
        and len(np.unique(ids)) >= MIN_FRAMES
        and min(len(np.unique(ids[z["angle"] == a])) for a in observe.ANGLES)
        >= MIN_PER_ANGLE
    )


def solve(k, s):
    data = observe.data(k, s)
    groups = law.structure(k)[0]
    raw, action = ZERO.copy(), ZERO.copy()
    details = []
    for group in groups:
        tables = []
        for part in PARTS:
            mask = np.isin(data["boxes"][:, 0, 5], group) & (data["part"] == part)
            tables.append({k: v[mask] for k, v in data.items()})
        sample = tables[0]
        if len(sample["frame"]):
            low, high = fractions(sample)
            avg = peers.reduce_frame(0.5 * (low + high), sample["frame"])
            raw[group, :2] = np.clip(np.median(avg, axis=0), -0.035, 0.035)
        for j in (0, 1):
            row = {
                "group": group,
                "axis": j,
                "accepted": False,
                "frames": [len(np.unique(z["frame"])) for z in tables],
                "matches": [len(z["frame"]) for z in tables],
            }
            details.append(row)
            if not all(enough(z) for z in tables):
                row["reason"] = "insufficient"
                continue
            probe = ZERO.copy()
            probe[group, j] = raw[group, j]
            trials = [evidence(k, tables[1], probe * a, j) for a in STEPS]
            best = int(
                np.argmax(
                    [r["worst"] if r["peak"] <= MAX_MOVE else -np.inf for r in trials]
                )
            )
            witness = evidence(k, tables[2], probe * STEPS[best], j)
            row.update(trials=trials, selected=best, witness=witness)
            if not trials[best]["pass"]:
                row["reason"] = "selection_failed"
            elif not witness["pass"]:
                row["reason"] = "witness_failed"
            else:
                row.update(reason="verified", accepted=True)
                action[group, j] = probe[group, j] * STEPS[best]
    correction = identify(data["boxes"], data["angle"], 319.75)
    resid = inconsistent(data["boxes"], data["angle"], 319.75, correction)
    return {
        "weight": k,
        "domain": s,
        "weight_sha256": digest(shift.FILES[k]),
        "calibration": digest(observe.path(k, s)),
        "total": len(correction),
        "median_unfitted_residual": np.median(abs(resid), axis=0).tolist()
        if len(resid)
        else None,
        "raw": raw.tolist(),
        "theta": action.tolist(),
        "decisions": details,
        "refused": not bool(action.any()),
    }


def verify(k, s, r, deep=True):
    try:
        if (
            k != r["weight"]
            or s != r["domain"]
            or r["weight_sha256"] != digest(shift.FILES[k])
            or not observe.valid(k, s)
            or r["calibration"] != digest(observe.path(k, s))
        ):
            return False
        out = ZERO.copy()
        raw = np.array(r["raw"])
        if (
            raw.shape != (3, 5)
            or not np.isfinite(raw).all()
            or np.max(abs(raw)) > 0.035
            or raw[:, 2:].any()
        ):
            return False
        groups = law.structure(k)[0]
        if len(r["decisions"]) != 2 * len(groups):
            return False
        for i, row in enumerate(r["decisions"]):
            g, j = divmod(i, 2)
            if row["group"] != groups[g] or row["axis"] != j:
                return False
            if row["reason"] == "insufficient":
                if row["accepted"] or "trials" in row:
                    return False
                continue
            if min(row["frames"]) < MIN_FRAMES or min(row["matches"]) < MIN_MATCHES:
                return False
            if len(row["trials"]) != len(STEPS):
                return False
            for ix, v in enumerate([*row["trials"], row["witness"]]):
                arr = np.array(v["frames"])
                if (
                    len(arr) != row["frames"][1 + int(ix == len(STEPS))]
                    or not np.isfinite(arr).all()
                ):
                    return False
                if (
                    abs(peers.independent(arr, BAND) - v["worst"]) > 1.0e-11
                    or peers.lower(arr, BAND)[1] != v["pivot"]
                ):
                    return False
                if v["pass"] != (
                    v["peak"] <= MAX_MOVE
                    and v["worst"] > FLOOR
                    and min(v["angle_means"]) > 0
                ):
                    return False
            best = int(
                np.argmax(
                    [
                        v["worst"] if v["peak"] <= MAX_MOVE else -np.inf
                        for v in row["trials"]
                    ]
                )
            )
            ok = row["trials"][best]["pass"] and row["witness"]["pass"]
            if best != row["selected"] or ok != row["accepted"]:
                return False
            if ok:
                out[groups[g], j] = raw[groups[g], j] * STEPS[best]
        if not np.array_equal(r["theta"], out) or r["refused"] == bool(out.any()):
            return False
        return not deep or json.dumps(
            solve(k, s), sort_keys=True, allow_nan=False
        ) == json.dumps(r, sort_keys=True, allow_nan=False)
    except (KeyError, IndexError, ValueError, TypeError, ArithmeticError):
        return False


def receipt(k, s):
    return observe.REPORT / "receipts" / f"{k}_{s}.json"


def run(wait):
    if (observe.REPORT / "lock.json").exists():
        raise FileExistsError("Experiment locked")
    todo = {(k, s) for k in observe.FILES for s in ("field", "real")}
    while todo:
        ready = [(k, s) for k, s in sorted(todo) if observe.valid(k, s)]
        if not ready:
            if not wait:
                return
            sleep(10)
            continue
        for k, s in ready:
            r = solve(k, s)
            if not verify(k, s, r):
                raise ValueError((k, s))
            p = receipt(k, s)
            if p.exists() and json.loads(p.read_text()) != r:
                raise ValueError("Stale result")
            save(p, r)
            print(
                k,
                s,
                r["total"],
                sum(x["accepted"] for x in r["decisions"]),
                np.round(np.array(r["theta"])[:, :2].ravel(), 4),
                flush=True,
            )
            todo.remove((k, s))


if __name__ == "__main__":
    run("--wait" in sys.argv)
