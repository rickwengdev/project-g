"""Cross-detector agreement on calibration probes, not oracle ground truth.

The scored model is NEVER a member of its own reference pool. Predict centre
and half-extent shifts in units of the original detection size. Certify the
proposed steps against other probes, after the actual decoder projection.
"""

import json
from functools import lru_cache

import numpy as np
import onnx
from scipy.special import expit

from experiments.l4.common import ZERO, finish

from . import responses
from .cert import _ties
from .common import HERE, digest
from .models import FILES, NEW, family, replay

PLAN = json.loads((HERE / "protocol.json").read_text())
REFERENCES = PLAN["peer_set"]
POINT = 0.4
OVERLAP = 0.45
QUORUM = 4
EPS = 1.0e-6
MIN_FRAMES = 12
RATIO = 1.25
LAMBDA = 0.7
CENTER_TOL = 0.001
HALF_TOL = 0.025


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


@lru_cache(maxsize=18)
def reference(k, s):
    return {name: decoded(k, raw)[0] for name, raw in responses.load(k, s).items()}


def mutual(p, q):
    """Symmetric best-IoU correspondences; neither party can be duplicated."""
    if not len(p) or not len(q):
        return np.empty(0, int), np.empty(0, int)
    a, b = p[:, :2], q[:, :2]
    inter = (
        (
            np.minimum((a + p[:, 2:4])[:, None], b + q[:, 2:4])
            - np.maximum(a[:, None], b)
        )
        .clip(0)
        .prod(2)
    )
    iou = inter / (p[:, 2:4].prod(1)[:, None] + q[:, 2:4].prod(1) - inter).clip(1.0e-8)
    j = iou.argmax(1)
    good = np.flatnonzero(
        (iou.max(1) >= OVERLAP) & (iou.argmax(0)[j] == np.arange(len(j)))
    )
    return good, j[good]


def motion(p, q):
    wh = p[:, 2:4].astype("d")
    dw = (q[:, 2:4].astype("d") - wh) * 0.5
    return np.column_stack((((q[:, :2].astype("d") - p[:, :2]) + dw) / wh, dw / wh))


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


def reduce_frame(x, frame):
    """One vote per independent generated array or calibration image."""
    group, ix, counts = np.unique(frame, return_inverse=True, return_counts=True)
    if x.ndim == 1:
        return np.bincount(ix, weights=x) / counts
    y = np.zeros((len(group), x.shape[1]))
    np.add.at(y, ix, x)
    return y / counts[:, None]


def lower(vector, ratio=RATIO):
    """Minimum weighted mean over all per-image weights in [1,ratio]."""
    a = np.sort(np.asarray(vector, dtype="d"))
    if not len(a) or not np.isfinite(a).all() or ratio < 1.0:
        raise ValueError("Invalid uncertainty set")
    cum = np.r_[0.0, a.cumsum()]
    objectives = (a.sum() + (ratio - 1.0) * cum) / (
        len(a) + (ratio - 1.0) * np.arange(len(a) + 1)
    )
    i = int(objectives.argmin())
    return float(objectives[i]), i


def independent(vector, ratio=RATIO):
    """Check the extremum separately by inverting a signed support function."""
    a = np.asarray(vector, "d")
    l, h = float(a.min()), float(a.max())
    for _ in range(55):
        t = 0.5 * (l + h)
        d = a - t
        if np.where(d < 0, ratio * d, d).sum() < 0:
            h = t
        else:
            l = t
    return (l + h) / 2


def proposal(values):
    central = np.median(values, axis=0)
    target = LAMBDA * central
    return np.r_[
        target[:2].clip(-0.028, 0.028),
        np.log1p(2 * target[2:].clip(-0.08, 0.08)).clip(-0.06, 0.06),
        0.0,
    ]


def risk(d, low, high):
    """Exact worst corner of the squared normalized center/extent gain."""
    if np.any(low > high) or not np.isfinite([d, low, high]).all():
        raise ValueError("Invalid reference bounds")
    worst = np.where(d >= 0, low, high)
    return (d * (2 * worst - d)).sum(1)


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
