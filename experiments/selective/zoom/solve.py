"""Estimate fixed grid displacement; discard the unidentifiable scale-proportional part."""

import json
import sys
from time import sleep

import numpy as np

from .. import peers
from ..common import digest, save
from ..orientation import solve as bounds
from ..transport import law, shift
from . import observe


def identify(boxes, amount, origin):
    """Known additive point offset in input pixels. Order is source, low, high."""
    b = np.asarray(boxes, "d")
    z = np.asarray(amount, "d")
    if (
        b.shape != (len(z), 3, 6)
        or not np.isfinite(b).all()
        or (b[:, :, 2:4] <= 0).any()
        or not np.isfinite(z).all()
        or (z <= 0.05).any()
        or (z >= 1).any()
        or not 319.5 <= origin <= 320.0
    ):
        raise ValueError("Unusable scale experiment")
    point = b[:, :, :2] + b[:, :, 2:4] * 0.5
    return origin - point[:, 0] + (point[:, 2] - point[:, 1]) / (2 * z[:, None])


def support(z):
    frames = z["frame"]
    return (
        len(frames) >= bounds.MIN_MATCHES
        and len(np.unique(frames)) >= bounds.MIN_FRAMES
        and min(len(np.unique(frames[z["amount"] == a])) for a in observe.SCALES)
        >= bounds.MIN_PER_ANGLE
    )


def estimate(k, z, j):
    """One additive readout direction per physical head. No hypothetical hidden weights."""
    box = z["boxes"][:, 0]
    num, width = law.data_layout(k)
    value = np.zeros((num, width))
    if not len(box):
        return value.ravel()
    h, dc, _ = law.basis(k, z["raw"], box, z["r"], j)
    if np.max(abs(h.reshape(len(h), num, width)[:, :, -1].sum(1) - 1.0)) > 1e-12:
        raise ValueError("Non-affine basis")
    delta = identify(z["boxes"], z["amount"], 319.75)[:, j]
    # The scale is inferred from the actual decoder derivative, including
    # scale constants on tied SCRFD heads and the softmax variance for DFL.
    usable = dc > 1.0e-5
    if not usable.any():
        return value.ravel()
    beta = peers.reduce_frame(
        np.clip(delta[usable] / dc[usable], -1.0, 1.0), z["frame"][usable]
    )
    value[:, -1] = np.clip(np.median(beta), -0.2, 0.2)
    return value.ravel()


def guard(k, z, j, b):
    box = z["boxes"][:, 0]
    wh = box[:, j + 2, None]
    d = law.motion(k, z["raw"], box, z["r"], j, b) / wh
    target = identify(z["boxes"], z["amount"], 319.75)[:, j] / wh[:, 0]
    ambiguity = 0.25 / wh[:, 0] + bounds.CENTER
    worst = d[:, 0] * (2 * target - d[:, 0]) - 2 * abs(d[:, 0]) * ambiguity
    worst -= d[:, 1] ** 2 + 2 * abs(d[:, 1]) * bounds.EXTENT
    v = peers.reduce_frame(worst, z["frame"])
    vmin, pivot = peers.lower(v, bounds.BAND)
    if abs(vmin - peers.independent(v, bounds.BAND)) > 1.0e-11:
        raise ArithmeticError("Witness discrepancy")
    means = []
    for a in observe.SCALES:
        take = z["amount"] == a
        means.append(float(peers.reduce_frame(worst[take], z["frame"][take]).mean()))
    maxabs = float(np.max(abs(d)))
    return {
        "bound": vmin,
        "pivot": pivot,
        "by_frame": v.tolist(),
        "max_action": maxabs,
        "means": means,
        "pass": bool(
            vmin > bounds.FLOOR and min(means) > 0 and maxabs <= bounds.MAX_MOVE
        ),
    }


def fit(k, s):
    data = observe.data(k, s)
    groups = law.structure(k)[0]
    proposal = np.zeros((len(groups), 2, int(np.prod(law.data_layout(k)))))
    theta = proposal.copy()
    details = []
    for g, group in enumerate(groups):
        folds = []
        for i in bounds.PARTS:
            use = np.isin(data["boxes"][:, 0, 5], group) & (data["part"] == i)
            folds.append({a: v[use] for a, v in data.items()})
        for j in range(2):
            item = {
                "levels": group,
                "axis": j,
                "accepted": False,
                "frames": [len(np.unique(z["frame"])) for z in folds],
                "pairs": [len(z["frame"]) for z in folds],
            }
            details.append(item)
            b = estimate(k, folds[0], j)
            proposal[g, j] = b
            if not all(support(z) for z in folds):
                item["reason"] = "insufficient"
                continue
            trials = [guard(k, folds[1], j, b * f) for f in bounds.STEPS]
            ix = int(
                np.argmax(
                    [
                        a["bound"] if a["max_action"] <= bounds.MAX_MOVE else -np.inf
                        for a in trials
                    ]
                )
            )
            witness = guard(k, folds[2], j, b * bounds.STEPS[ix])
            item.update(selection=trials, chosen=ix, witness=witness)
            if not trials[ix]["pass"]:
                item["reason"] = "selection_failed"
            elif not witness["pass"]:
                item["reason"] = "witness_failed"
            else:
                theta[g, j] = b * bounds.STEPS[ix]
                item.update(accepted=True, reason="verified")
    return {
        "key": k,
        "domain": s,
        "source": digest(shift.FILES[k]),
        "probes": digest(observe.path(k, s)),
        "pairs": len(data["part"]),
        "decisions": details,
        "raw": proposal.tolist(),
        "coeff": theta.tolist(),
        "accepted": sum(item["accepted"] for item in details),
        "abstain": not bool(theta.any()),
    }


def verify(k, s, r):
    if json.dumps(r, sort_keys=True, allow_nan=False) != json.dumps(
        fit(k, s), sort_keys=True, allow_nan=False
    ):
        return False
    action = np.zeros_like(np.array(r["coeff"]))
    for i, row in enumerate(r["decisions"]):
        g, j = divmod(i, 2)
        if row["reason"] == "insufficient":
            if row["accepted"]:
                return False
            continue
        for v in [*row["selection"], row["witness"]]:
            b = peers.independent(v["by_frame"], bounds.BAND)
            if abs(b - v["bound"]) > 1.0e-11:
                return False
            if v["pass"] != (
                v["bound"] > bounds.FLOOR
                and min(v["means"]) > 0
                and v["max_action"] <= bounds.MAX_MOVE
            ):
                return False
        ix = row["chosen"]
        ok = row["selection"][ix]["pass"] and row["witness"]["pass"]
        if ok != row["accepted"]:
            return False
        if ok:
            action[g, j] = np.array(r["raw"][g][j]) * bounds.STEPS[ix]
    return np.array_equal(action, r["coeff"]) and r["abstain"] == bool(not action.any())


def receipt(k, s):
    return observe.REPORT / "receipts" / f"{k}_{s}.json"


def run(wait):
    if (observe.REPORT / "lock.json").exists():
        raise FileExistsError("Study frozen")
    todo = {(k, s) for k in observe.FILES for s in ["field", "real"]}
    while todo:
        ready = [(k, s) for k, s in sorted(todo) if observe.valid(k, s)]
        if not ready:
            if wait:
                sleep(14)
                continue
            return
        for k, s in ready:
            r = fit(k, s)
            if not verify(k, s, r):
                raise ArithmeticError("Could not verify")
            p = receipt(k, s)
            if p.exists() and json.loads(p.read_text()) != r:
                raise ValueError("Unexpected calibration change")
            save(p, r)
            print(k, s, r["pairs"], r["accepted"], flush=True)
            todo.remove((k, s))


if __name__ == "__main__":
    run("--wait" in sys.argv)
