"""Learn break-even slopes without supervision, then bound the ranking functional."""

import json
import sys
from itertools import product

import numpy as np
import onnx

from experiments.l4 import distance
from experiments.l4.common import ZERO, finish

from .. import models, peers
from ..common import HERE, OUT, ROOT, digest, save
from ..transport import fit as transport
from ..transport import shift

WORK = ROOT / "rank"
REPORT = OUT / "rank"
POLICY = HERE / "rank/policy.json"
GRID = (0.0, -0.03, -0.06, -0.12)
STEPS = (1.0, 0.5, 0.25)
FLOOR = 1.0e-6
AMBIGUITY = 0.025
RATIO = 1.10
DOMAINS = ("field", "real")
FILES = shift.FILES


def groups(k):
    if not k.startswith("scrfd"):
        return [[j] for j in range(3)]
    m = onnx.load(FILES[k])
    params = {t.name: t for t in m.graph.initializer}
    d = {}
    for i, p in enumerate(distance._heads(m, params, k)):
        d.setdefault(tuple(p[0]), []).append(i)
    return list(d.values())


def grid(k):
    heads = groups(k)
    for values in product(GRID, repeat=len(heads)):
        if max(values) < 0:
            continue
        row = ZERO.copy()
        for g, v in zip(heads, values, strict=True):
            row[g, 4] = v
        yield row


def active(k, x):
    a, ix = shift.admitted(k, x)
    marked = a.copy()
    marked[:, 5] = np.arange(len(a))
    p = finish(marked)
    ids = p[(p[:, 4] >= 0.12) & (p[:, 2:4] >= 1.0).all(1), 5].astype(int)[:180]
    return a[ids], x[ix[ids]]


def agreement(p, q):
    out = np.zeros(len(p))
    i, j = peers.mutual(p, q)
    a, b = p[i].astype("d"), q[j].astype("d")
    lo = np.maximum(a[:, :2], b[:, :2])
    hi = np.minimum(a[:, :2] + a[:, 2:4], b[:, :2] + b[:, 2:4])
    ab = (hi - lo).clip(min=0.0).prod(1)
    u = a[:, 2:4].prod(1) + b[:, 2:4].prod(1) - ab
    out[i] = np.sqrt(b[:, 4]) * ab / u
    return out


def inputs(k, s):
    ref = (
        [j for j in peers.REFERENCES if models.family(j) != "YOLOv5"]
        if k == "yv2"
        else peers.peers(k)
    )
    tables = [peers.reference(j, s) for j in ref]
    rows = []
    for i, (name, x) in enumerate(shift.get(k, s).items()):
        p, z = active(k, x)
        if not len(p):
            continue
        y = np.column_stack([agreement(p, table[name]) for table in tables])
        rows.append((np.full(len(p), i, int), p, z, y))
    if not rows:
        return [], ref
    frame, p, z, y = [np.concatenate(v) for v in zip(*rows, strict=True)]
    # Exact leave-one-out consensus, each column deletes one entire reference family.
    values = np.column_stack(
        [y.mean(1), (y.sum(1, keepdims=True) - y) / (len(ref) - 1)]
    )
    part = transport.partition(frame, s)
    return [
        {
            "frame": frame[part == d],
            "p": p[part == d],
            "x": z[part == d],
            "values": values[part == d],
        }
        for d in range(3)
    ], ref


def weights(score):
    if score.ndim != 1 or not len(score) or not np.isfinite(score).all():
        raise ValueError("Empty or invalid scores")
    # Stable tie positions are fixed by image and row order.
    order = np.argsort(-score, kind="stable")
    w = 1.0 / np.sqrt(np.arange(1, len(score) + 1) / len(score) + 0.01)
    a = np.empty_like(w)
    a[order] = w / w.sum()
    return a


def utility(k, sample, step):
    before = sample["p"]
    after = shift.replay(k, sample["x"], step)
    if len(before) != len(after) or not np.array_equal(before[:, 5], after[:, 5]):
        raise ValueError(("Rank-only row identity changed", k))
    delta = weights(after[:, 4]) - weights(before[:, 4])
    if abs(delta.sum()) > 1.0e-12 or abs(after[:, :4] - before[:, :4]).max() > 0.02:
        raise ValueError(("Rank-only geometry changed", k))
    return delta


def assess(k, data, step):
    d = utility(k, data, step)
    frame, inv = np.unique(data["frame"], return_inverse=True)
    g = d[:, None] * data["values"] - AMBIGUITY * abs(d[:, None])
    # Multiply by number of frames so that the unweighted mean is exactly
    # the original (sum-normalized) discounted utility difference.
    table = np.zeros((len(frame), g.shape[1]))
    np.add.at(table, inv, g * len(frame))
    bounds = [peers.lower(v, RATIO) for v in table.T]
    for v, (u, _) in zip(table.T, bounds, strict=True):
        if abs(peers.independent(v, RATIO) - u) > 1e-12:
            raise ArithmeticError("Rank bound")
    worst = min(x[0] for x in bounds)
    moved = len(np.unique(data["frame"][d != 0]))
    return {
        "min": worst,
        "moved": moved,
        "n": len(frame),
        "rows": len(d),
        "pass": bool(worst > FLOOR and moved >= 8 and len(frame) >= 16),
        "bound": bounds,
        "sum_delta": float(d.sum()),
        "worst_frame_table": table.tolist(),
    }


def fit(k, s):
    data, ref = inputs(k, s)
    trial = list(grid(k))
    row = {
        "key": k,
        "domain": s,
        "peers": ref,
        "weight_sha256": digest(FILES[k]),
        "policy": digest(POLICY),
        "groups": groups(k),
        "candidates": len(trial),
        "raw": ZERO.tolist(),
        "theta": ZERO.tolist(),
        "abstain": True,
    }
    if (
        len(trial) == 1
        or len(data) != 3
        or any(len(np.unique(v["frame"])) < 16 for v in data)
    ):
        row["reason"] = "no_rank_freedom_or_low_support"
        return row
    gains = [float(utility(k, data[0], t) @ data[0]["values"][:, 0]) for t in trial]
    ix = int(np.argmax(gains))
    best = trial[ix]
    row.update(raw=best.tolist(), nominal=gains, proposal_idx=ix)
    if not best.any():
        row["reason"] = "no_positive_order_change"
        return row
    options = [assess(k, data[1], slope * best) for slope in STEPS]
    winner = int(np.argmax([r["min"] if r["moved"] >= 8 else -np.inf for r in options]))
    final = best * STEPS[winner]
    extra = assess(k, data[2], final)
    row.update(chosen=winner, selection=options, witness=extra)
    if not options[winner]["pass"]:
        row["reason"] = "selection_rejected"
    elif not extra["pass"]:
        row["reason"] = "witness_rejected"
    else:
        row.update(theta=final.tolist(), reason="accepted", abstain=False)
    return row


def verify(k, s, r):
    """Always regenerate responses-to-proposal, selection and witness reductions."""
    if json.dumps(fit(k, s), allow_nan=False, sort_keys=True) != json.dumps(
        r, allow_nan=False, sort_keys=True
    ):
        return False
    if r["abstain"] == bool(np.any(r["theta"])):
        return False
    if "selection" not in r:
        return bool(r["abstain"])
    for check in [*r["selection"], r["witness"]]:
        witness = np.array(check["worst_frame_table"], "d")
        b = min(peers.independent(x, RATIO) for x in witness.T)
        if abs(b - check["min"]) > 1.0e-11:
            return False
        if check["pass"] != (
            check["min"] > FLOOR and check["moved"] >= 8 and check["n"] >= 16
        ):
            return False
    return r["abstain"] != (
        r["selection"][r["chosen"]]["pass"] and r["witness"]["pass"]
    )


def receipt(k, s):
    return REPORT / "receipts" / f"{k}_{s}.json"


def run(keys):
    if (REPORT / "lock.json").exists():
        raise FileExistsError("Ranking locked")
    for s in DOMAINS:
        for k in keys or sorted(FILES):
            r = fit(k, s)
            if not verify(k, s, r):
                raise ValueError(k)
            p = receipt(k, s)
            if p.exists() and json.loads(p.read_text()) != json.loads(json.dumps(r)):
                raise ValueError("Stale fit")
            save(p, r)
            print(
                k, s, r["reason"], np.round(np.array(r["theta"])[:, 4], 4), flush=True
            )


if __name__ == "__main__":
    run(sys.argv[1:])
