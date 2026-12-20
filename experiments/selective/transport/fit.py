"""Nuisance-orthogonal, label-free drift estimation with a separate witness set."""

import sys
from itertools import product
from time import sleep

import numpy as np
import onnx

from experiments.l4.build import audit
from experiments.l4.convert import transform

from ..common import digest, save
from ..peers import independent, lower, reduce_frame
from . import law, shift

REPORT = shift.REPORT
FLOOR = 1.0e-7
STEPS = (1.0, 0.5, 0.25, 0.125)
METHODS = {"synthetic": "field", "photographic": "real"}
BAND = 1.15
TOL = np.array([0.0005, 0.002])
COMMON = np.array([0.025, 0.04])


def partition(frame, s):
    return ((frame // 6) if s == "field" else frame) % 3


def solve(k, z, j):
    """Ridge-Huber fit for pairwise disagreement in the zero mean subspace."""
    size = np.maximum(1.0, (z["p"][:, 2 + j].astype("d") + z["q"][:, 2 + j]) / 2)
    h, dc, dw = law.basis(k, z["a"], z["p"], z["geometry"][:, 0], j)
    l = h * (dc / size)[:, None]
    lw = h * (dw / size)[:, None]
    b, dc, dw = law.basis(k, z["b"], z["q"], np.ones(len(h)), j)
    r = b * (dc / size)[:, None]
    rw = b * (dw / size)[:, None]
    center = (
        (z["p"][:, j] - z["q"][:, j]) + (z["p"][:, 2 + j] - z["q"][:, 2 + j]) * 0.5
    ) / size
    delta = l - r
    com = l + r
    # First-order translation and extent changes average to zero in the fit set.
    con = np.stack([com.mean(0), (lw + rw).mean(0)])
    _u, s, v = np.linalg.svd(con, full_matrices=True)
    rank = int(np.sum(s > max(1.0e-10, s.max() * 1.0e-8)))
    null = v[rank:].T
    if not null.shape[1]:
        return np.zeros(len(con[0]))
    a = delta @ null
    d = com @ null
    y = lw @ null
    t = rw @ null
    ridge = (0.004 * np.mean(a**2) * max(1, a.shape[1]) + 0.00002) * np.eye(a.shape[1])
    penalty = (0.12 * d.T @ d + 0.5 * y.T @ y + 0.5 * t.T @ t) / len(a) + ridge
    coef = np.zeros(a.shape[1])
    reliability = (z["p"][:, 4] * z["q"][:, 4]).astype("d") ** 0.5
    for _ in range(5):
        error = center + a @ coef
        weight = reliability * np.minimum(1.0, 0.06 / np.maximum(abs(error), 1.0e-10))
        weight /= max(1.0e-10, weight.sum())
        coef = np.linalg.solve(
            a.T @ (a * weight[:, None]) + penalty, -a.T @ (weight * center)
        )
    coeff = null @ coef
    # A fit-set trust region only; certification uses the exact deployed nonlinearity.
    maxstep = max(float(np.max(np.abs(l @ coeff))), float(np.max(np.abs(r @ coeff))))
    return coeff * min(1.0, 0.065 / max(1.0e-10, maxstep))


def bound(common_error, da, db, frames):
    """Worst decrease in paired centre plus half-extent squared residual.

    T = midpoint + population shift + individual bounded departure. The shift
    is common to all pairs in the group; the departure varies independently.
    """
    baseline = (
        -common_error * (da - db) - 0.5 * (da * da + db * db) - TOL * abs(da + db)
    ).sum(1)
    common = da + db
    samples = reduce_frame(np.column_stack([baseline, common]), frames)
    corners = []
    for bits in product((-1, 1), repeat=2):
        values = samples[:, 0] + samples[:, 1:] @ (COMMON * bits)
        estim, pivot = lower(values, BAND)
        if abs(estim - independent(values, BAND)) > 1.0e-12:
            raise ValueError("Bound check")
        corners.append([float(estim), int(pivot)])
    result = {
        "worst": min(v[0] for v in corners),
        "corners": corners,
        "summary": samples.tolist(),
        "maximum": max(float(np.max(abs(da))), float(np.max(abs(db)))),
    }
    result["pass"] = bool(result["maximum"] <= 0.10 and result["worst"] > FLOOR)
    return result


def assess(k, z, j, coef):
    size = 0.5 * (z["p"][:, 2 + j].astype("d") + z["q"][:, 2 + j])
    half = 0.5 * (z["p"][:, 2 + j] - z["q"][:, 2 + j])
    dif = np.column_stack([z["p"][:, j] - z["q"][:, j] + half, half]) / (
        2 * size[:, None]
    )
    da = law.motion(k, z["a"], z["p"], z["geometry"][:, 0], j, coef) / size[:, None]
    db = law.motion(k, z["b"], z["q"], np.ones(len(half)), j, coef) / size[:, None]
    return bound(dif, da, db, z["frame"])


def estimate(k, domain):
    data = shift.read(k, domain)
    stage = partition(data["frame"], domain)
    groups = law.structure(k)[0]
    n, d = law.data_layout(k)
    coeff = np.zeros((len(groups), 2, n * d))
    raw = coeff.copy()
    receipt = []
    for idx, group in enumerate(groups):
        tables = []
        for i in (0, 1, 2):
            use = np.isin(data["p"][:, 5], group) & (stage == i)
            tables.append({v: y[use] for v, y in data.items()})
        inputs = [len(np.unique(z["frame"])) for z in tables]
        pairs = [len(z["p"]) for z in tables]
        for j in range(2):
            desc = {
                "group": group,
                "axis": j,
                "frames": inputs,
                "pairs": pairs,
                "accepted": False,
            }
            receipt.append(desc)
            if min(inputs) < 8 or min(pairs) < 24:
                desc["reason"] = "insufficient_matched_probes"
                continue
            beta = solve(k, tables[0], j)
            raw[idx, j] = beta
            scores = [assess(k, tables[1], j, beta * step) for step in STEPS]
            best = int(
                np.argmax(
                    [s["worst"] if s["maximum"] <= 0.1 else -np.inf for s in scores]
                )
            )
            witness = assess(k, tables[2], j, beta * STEPS[best])
            desc.update(selection=scores, chosen=best, witness=witness)
            if not scores[best]["pass"]:
                desc["reason"] = "no_safe_step"
            elif not witness["pass"]:
                desc["reason"] = "independent_witness_failed"
            else:
                desc.update(accepted=True, reason="both_bounds_positive")
                coeff[idx, j] = beta * STEPS[best]
    return {
        "key": k,
        "domain": domain,
        "sha256": digest(shift.FILES[k]),
        "probes": digest(shift.pair_file(k, domain)),
        "accepted": int(sum(x["accepted"] for x in receipt)),
        "abstain": not bool(coeff.any()),
        "raw": raw.tolist(),
        "coeff": coeff.tolist(),
        "decisions": receipt,
    }


def verify(result, deep=False):
    try:
        k = result["key"]
        s = result["domain"]
        if (
            digest(shift.FILES[k]) != result["sha256"]
            or digest(shift.pair_file(k, s)) != result["probes"]
        ):
            return False
        groups = law.structure(k)[0]
        arr = np.asarray(result["coeff"], "d")
        proposals = np.asarray(result["raw"], "d")
        actual = np.zeros_like(arr)
        if arr.shape != (len(groups), 2, int(np.prod(law.data_layout(k)))) or len(
            result["decisions"]
        ) != 2 * len(groups):
            return False
        num = 0
        for i, item in enumerate(result["decisions"]):
            g, j = divmod(i, 2)
            if item["group"] != groups[g] or item["axis"] != j:
                return False
            if min(item["pairs"]) < 24 or min(item["frames"]) < 8:
                if item["accepted"] or item["reason"] != "insufficient_matched_probes":
                    return False
                continue
            if len(item["selection"]) != len(STEPS):
                return False
            for n, r in enumerate([*item["selection"], item["witness"]]):
                sums = np.array(r["summary"])
                if (
                    sums.shape != (item["frames"][1 + (n == len(STEPS))], 3)
                    or not np.isfinite(sums).all()
                ):
                    return False
                under = []
                for bits, c in zip(
                    product((-1, 1), repeat=2), r["corners"], strict=True
                ):
                    vals = sums[:, 0] + sums[:, 1:] @ (COMMON * bits)
                    if (
                        abs(independent(vals, BAND) - c[0]) > 1.0e-11
                        or lower(vals, BAND)[1] != c[1]
                    ):
                        return False
                    under.append(c[0])
                if min(under) != r["worst"] or r["pass"] != (
                    r["maximum"] <= 0.1 and min(under) > FLOOR
                ):
                    return False
            best = int(
                np.argmax(
                    [
                        r["worst"] if r["maximum"] <= 0.1 else -np.inf
                        for r in item["selection"]
                    ]
                )
            )
            yes = item["selection"][best]["pass"] and item["witness"]["pass"]
            if best != item["chosen"] or yes != item["accepted"]:
                return False
            if yes:
                actual[g, j] = proposals[g, j] * STEPS[best]
                num += 1
        if (
            not np.array_equal(actual, arr)
            or result["abstain"] != (not bool(arr.any()))
            or num != result["accepted"]
        ):
            return False
        return not deep or result == estimate(k, s)
    except (KeyError, ValueError, TypeError, IndexError):
        return False


def compile_model(k, coeff, dest):
    if not np.any(coeff):
        return shift.FILES[k]
    if dest.resolve() in [x.resolve() for x in shift.FILES.values()]:
        raise ValueError("Source protected")
    model = onnx.load(shift.FILES[k])
    changed = transform(model, law.ops(k, model, coeff))
    if not changed:
        raise ValueError("Empty nonzero correction")
    onnx.checker.check_model(model)
    dest.parent.mkdir(parents=True, exist_ok=True)
    onnx.save(model, dest)
    audit(shift.FILES[k], dest)
    return dest


def run(wait):
    if (REPORT / "lock.json").exists():
        raise FileExistsError("Experiment locked")
    pending = {(k, s) for k in shift.FILES for s in METHODS.values()}
    while pending:
        ready = [
            (k, s)
            for k, s in sorted(pending)
            if shift.pair_file(k, s).with_suffix(".ok").is_file()
        ]
        if not ready:
            if not wait:
                raise FileNotFoundError(pending)
            sleep(6)
            continue
        for k, s in ready:
            r = estimate(k, s)
            if not verify(r, deep=True):
                raise ValueError((k, s))
            save(REPORT / "receipts" / f"{k}_{s}.json", r)
            print(k, s, r["accepted"], len(r["decisions"]), flush=True)
            pending.remove((k, s))


if __name__ == "__main__":
    run("--wait" in sys.argv)
