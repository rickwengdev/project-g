"""The frozen peer procedure with a new target registry, no global monkeypatch.

The five target-facing functions below retain the original AST exactly.
assert_same_method checks this before use. Geometry projection, source file
paths and new response arrays are supplied by this separate adapter.
"""

from __future__ import annotations

import ast
from pathlib import Path

import numpy as np
import onnx
from scipy.special import expit

from experiments.l4.common import ZERO, finish
from experiments.selective import models as old
from experiments.selective import peers as frozen
from experiments.selective import responses as previous
from experiments.selective.cert import _ties
from experiments.selective.common import digest
from experiments.selective.peers import (
    CENTER_TOL,
    EPS,
    HALF_TOL,
    MIN_FRAMES,
    OVERLAP,
    POINT,
    QUORUM,
    RATIO,
    REFERENCES,
    independent,
    lower,
    motion,
    mutual,
    proposal,
    reduce_frame,
    reference,
    risk,
)

from . import calibration, models

FILES = models.FILES
NEW = set(models.KEYS)
replay = models.replay


def family(k):
    return models.family(k) if k in NEW else old.family(k)


class responses:
    COUNT = calibration.COUNT
    load = staticmethod(calibration.load)

    @staticmethod
    def result(k, s):
        return calibration.result(k, s) if k in NEW else previous.result(k, s)


def assert_same_method():
    calibration.signatures()

    def methods(path):
        names = {"peers", "decoded", "matches", "fit", "verify"}
        body = ast.parse(Path(path).read_text()).body
        return {
            n.name: ast.dump(n)
            for n in body
            if isinstance(n, ast.FunctionDef) and n.name in names
        }

    current = methods(__file__)
    if len(current) != 5 or current != methods(frozen.__file__):
        raise ValueError("Divergence from the frozen peer method")
    for k in models.KEYS:
        if (
            peers(k) != frozen.peers("m6s")
            or len(peers(k)) != 8
            or any(family(p) == "YOLOv6" for p in peers(k))
        ):
            raise ValueError("Target-family reference leakage")


def peers(k):
    return [p for p in REFERENCES if family(p) != family(k)]


def decoded(k, x):
    """Keep a stable mapping from a post-NMS row to its pre-NMS detector output."""
    pre = replay(k, x)
    if not len(pre):
        return np.empty((0, 6), "f"), np.array([], int)
    marked = pre.copy()
    marked[:, 5] = np.arange(len(pre))
    selected = finish(marked)
    idx = selected[
        (selected[:, 4] >= POINT) & (selected[:, 2:4] >= 1.0).all(1), 5
    ].astype(int)
    if len(pre) == len(x):
        return pre[idx], idx
    if k in NEW:
        admitted = x[:, 4] > 0.05
    elif k.startswith(("y5", "y7", "yolo5")):
        admitted = expit(x[:, 11]) * expit(x[:, 12]) > 0.05
    else:
        raise ValueError("Unknown proposal rule")
    if int(admitted.sum()) != len(pre):
        raise ValueError("Incompatible sparse head")
    return pre[idx], np.flatnonzero(admitted)[idx]


def matches(k, s):
    data = responses.load(k, s)
    others = peers(k)
    frozen = [reference(j, s) for j in others]
    rows = []
    for i, (name, raw) in enumerate(data.items()):
        p, idx = decoded(k, raw)
        if not len(p):
            continue
        residual = np.full((len(p), len(others), 4), np.nan)
        for col, table in enumerate(frozen):
            ii, jj = mutual(p, table[name])
            residual[ii, col] = motion(p[ii], table[name][jj])
        valid = np.isfinite(residual[:, :, 0]).sum(1) >= QUORUM
        if not valid.any():
            continue
        residual = residual[valid]
        common = np.nanmedian(residual, axis=1)
        # Interval contains every leave-one-peer-out median. Components can
        # vary independently, a conservative superset of realizable changes.
        perturb = np.stack(
            [common]
            + [
                np.nanmedian(np.delete(residual, j, axis=1), axis=1)
                for j in range(len(others))
            ]
        )
        rows.append(
            (
                np.full(valid.sum(), i),
                p[valid],
                raw[idx[valid]],
                common,
                perturb.min(0),
                perturb.max(0),
            )
        )
    if not rows:
        return None
    frame, p, x, ref, lo, hi = (np.concatenate(v) for v in zip(*rows, strict=True))
    np.testing.assert_allclose(replay(k, x), p, atol=1.0e-4, rtol=1.0e-6)
    # Keep frequency strata balanced across fit and witness halves.
    witness = (frame // 6) % 2 == 1 if s == "field" else frame % 2 == 1
    return frame, p, x, ref, lo, hi, witness


def fit(k, s):
    if s not in responses.COUNT:
        raise ValueError(s)
    model = onnx.load(FILES[k])
    groups = _ties(model, k)
    raw = ZERO.copy()
    theta = ZERO.copy()
    receipt = {
        "domain": s,
        "key": k,
        "base": digest(FILES[k]),
        "reference": peers(k),
        "source_sha256": {j: digest(responses.result(j, s)) for j in [k, *peers(k)]},
        "groups": [],
        "constants": {
            "eps": EPS,
            "min_frames": MIN_FRAMES,
            "weight_ratio": RATIO,
            "center_tol": CENTER_TOL,
            "half_tol": HALF_TOL,
            "overlap": OVERLAP,
            "quorum": QUORUM,
        },
    }
    sample = matches(k, s)
    for group in groups:
        rec = {"levels": group, "axes": []}
        receipt["groups"].append(rec)
        if sample is None:
            rec.update(status="no_consensus", fit=0, witness=0)
            continue
        ids, boxes, x, ref, low, high, wit = sample
        same = np.isin(boxes[:, 5], group)
        a, b = same & ~wit, same & wit
        count_a, count_b = len(np.unique(ids[a])), len(np.unique(ids[b]))
        rec.update(
            fit=count_a,
            witness=count_b,
            fit_pairs=int(a.sum()),
            witness_pairs=int(b.sum()),
        )
        if count_a:
            raw[group] = proposal(reduce_frame(ref[a], ids[a]))
        if min(count_a, count_b) < MIN_FRAMES:
            rec.update(status="insufficient_frames")
            continue
        rec.update(status="checked")
        for axis in [0, 1]:
            dim = [axis, axis + 2]
            base = boxes[b]
            tolerance = np.zeros((len(base), 2))
            tolerance[:, 0] = CENTER_TOL + 0.08 / base[:, 2 + axis]
            tolerance[:, 1] = HALF_TOL
            lo = low[b][:, dim] - tolerance
            hi = high[b][:, dim] + tolerance
            trials = []
            for which in ("both", "center", "size"):
                for factor in (1.0, 0.5, 0.25):
                    step = ZERO.copy()
                    step[np.ix_(group, dim)] = raw[np.ix_(group, dim)] * factor
                    if which != "both":
                        step[group, axis + (2 if which == "center" else 0)] = 0.0
                    changed = replay(k, x[b], step)
                    if len(changed) != len(base):
                        raise ValueError("Geometry-only membership changed")
                    d = motion(base, changed)[:, dim]
                    v = reduce_frame(risk(d, lo, hi), ids[b])
                    bound, pivot = lower(v)
                    if abs(independent(v) - bound) > 1.0e-12:
                        raise ArithmeticError("Unverified bound")
                    trials.append(
                        {
                            "which": which,
                            "factor": factor,
                            "bound": bound,
                            "pivot": pivot,
                            "per_frame": v.tolist(),
                            "step": step[group[0], dim].tolist(),
                        }
                    )
            i = int(np.argmax([v["bound"] for v in trials]))
            accepted = trials[i]["bound"] > EPS
            choice = trials[i]["step"] if accepted else [0.0, 0.0]
            theta[np.ix_(group, dim)] = choice
            rec["axes"].append(
                {
                    "name": "xy"[axis],
                    "best": i,
                    "accepted": bool(accepted),
                    "step": choice,
                    "trials": trials,
                }
            )
    receipt.update(
        raw=raw.tolist(), theta=theta.tolist(), abstain=not bool(theta.any())
    )
    if not verify(k, s, theta, receipt):
        raise ValueError("Invalid generated receipt")
    return raw, theta, receipt


def verify(k, s, t, receipt):
    """Verify data bindings, minimax arithmetic and decisions. Re-fit to audit raw arrays."""
    try:
        if (
            receipt["key"] != k
            or receipt["domain"] != s
            or peers(k) != receipt["reference"]
            or receipt["base"] != digest(FILES[k])
        ):
            return False
        if receipt["source_sha256"] != {
            j: digest(responses.result(j, s)) for j in [k, *peers(k)]
        }:
            return False
        if receipt["constants"] != {
            "eps": EPS,
            "min_frames": MIN_FRAMES,
            "weight_ratio": RATIO,
            "center_tol": CENTER_TOL,
            "half_tol": HALF_TOL,
            "overlap": OVERLAP,
            "quorum": QUORUM,
        }:
            return False
        if [z["levels"] for z in receipt["groups"]] != _ties(onnx.load(FILES[k]), k):
            return False
        selected = ZERO.copy()
        proposed = np.array(receipt["raw"])
        for item in receipt["groups"]:
            ix = item["levels"]
            if min(item["fit"], item["witness"]) < MIN_FRAMES:
                if item["axes"] or item["status"] not in (
                    "insufficient_frames",
                    "no_consensus",
                ):
                    return False
                continue
            if item["status"] != "checked" or len(item["axes"]) != 2:
                return False
            for j, c in enumerate(item["axes"]):
                if c["name"] != "xy"[j] or len(c["trials"]) != 9:
                    return False
                gains = []
                for n, v in enumerate(c["trials"]):
                    if (
                        not np.isfinite(v["bound"])
                        or len(v["per_frame"]) != item["witness"]
                        or abs(independent(v["per_frame"]) - v["bound"]) > 1.0e-12
                    ):
                        return False
                    which = ["both", "center", "size"][n // 3]
                    factor = [1.0, 0.5, 0.25][n % 3]
                    d = proposed[ix[0], [j, 2 + j]] * factor
                    if which != "both":
                        d[1 if which == "center" else 0] = 0.0
                    if (
                        v["which"] != which
                        or v["factor"] != factor
                        or not np.array_equal(v["step"], d)
                        or lower(v["per_frame"])[1] != v["pivot"]
                    ):
                        return False
                    gains.append(v["bound"])
                i = int(np.argmax(gains))
                accept = gains[i] > EPS
                p = c["trials"][i]["step"] if accept else [0.0, 0.0]
                if (
                    c["best"] != i
                    or c["accepted"] != accept
                    or not np.array_equal(c["step"], p)
                ):
                    return False
                selected[np.ix_(ix, [j, j + 2])] = p
        return bool(
            np.array_equal(t, selected)
            and np.array_equal(receipt["theta"], t)
            and receipt["abstain"] == (not t.any())
        )
    except (KeyError, TypeError, ValueError, ArithmeticError, IndexError):
        return False
