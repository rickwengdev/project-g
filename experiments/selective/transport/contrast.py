"""Nuisance-orthogonal estimation from conditional, cross-family residuals."""

from functools import lru_cache

import numpy as np

from .. import peers, responses, target
from ..common import digest, save
from . import law, shift
from .fit import BAND, COMMON, FLOOR, REPORT, STEPS, TOL, partition

METHODS = ("contrast_field", "contrast_real")


@lru_cache(maxsize=2)
def ratios(domain):
    if domain == "field":
        return np.ones(responses.COUNT[domain])
    return np.array(
        [640.0 / max(im.shape[:2]) for name, im in responses.images(domain)]
    )


def pairs(k, s):
    sample = target.samples(k, s)[0] if k == "yv2" else peers.matches(k, s)
    frames, box, x, median, *_ = sample
    r = ratios(s)[frames]
    box = box.astype("d")
    box[:, :4] *= r[:, None]
    return {"frame": frames, "box": box, "x": x, "r": r, "ref": median}


def estimate_coeff(k, z, j, neutral=True):
    p = z["box"]
    h, dc, dw = law.basis(k, z["x"], p, z["r"], j)
    width = p[:, 2 + j]
    a = (dc / width)[:, None] * h
    d = (dw / width)[:, None] * h
    y = z["ref"][:, j]
    constraint = np.stack([a.mean(0), d.mean(0)])
    if neutral:
        _, value, basis = np.linalg.svd(constraint, full_matrices=True)
        rank = int(np.sum(value > max(value.max() * 1.0e-8, 1.0e-10)))
        null = basis[rank:].T
    else:
        null = np.eye(a.shape[1])
    if not null.shape[1]:
        return np.zeros(a.shape[1]), 0.0
    x = a @ null
    m = d @ null
    # Prevent shape transfer and shrink sparse directions.
    ridge = (0.014 * np.mean(x * x) * x.shape[1] + 0.00003) * np.eye(x.shape[1]) + (
        m.T @ m
    ) / len(x)
    beta = np.zeros(x.shape[1])
    for _ in range(5):
        error = y - x @ beta
        weights = np.minimum(1.0, 0.055 / abs(error).clip(1.0e-9)) * np.sqrt(p[:, 4])
        weights /= weights.sum()
        beta = np.linalg.solve(
            x.T @ (weights[:, None] * x) + ridge, x.T @ (y * weights)
        )
    b = null @ beta
    b *= min(1.0, 0.075 / max(abs(a @ b).max(), abs(d @ b).max(), 1.0e-8))
    return b, float(abs(constraint @ b).max())


def gains(k, z, j, beta):
    p = z["box"]
    m = law.motion(k, z["x"], p, z["r"], j, beta) / p[:, 2 + j, None]
    reference = z["ref"][:, [j, 2 + j]]
    base = (2 * m * reference - m * m - 2 * abs(m) * TOL).sum(1)
    by_frame = peers.reduce_frame(np.column_stack([base, 2 * m]), z["frame"])
    result = []
    for cx in [-1, 1]:
        for cy in [-1, 1]:
            e = by_frame[:, 0] + by_frame[:, 1:] @ (COMMON * [cx, cy])
            g, ix = peers.lower(e, BAND)
            if abs(g - peers.independent(e, BAND)) > 1.0e-11:
                raise RuntimeError("Bound failed")
            result.append((g, ix))
    value = min(v[0] for v in result)
    maximum = float(np.max(abs(m)))
    return {
        "bound": value,
        "peak": maximum,
        "pass": value > FLOOR and maximum <= 0.1,
        "corners": result,
        "per_frame": by_frame.tolist(),
    }


def fit(k, source):
    data = pairs(k, source)
    stage = partition(data["frame"], source)
    groups = law.structure(k)[0]
    shape = (len(groups), 2, int(np.prod(law.data_layout(k))))
    out, naive, raw = np.zeros(shape), np.zeros(shape), np.zeros(shape)
    details = []
    for ix, group in enumerate(groups):
        tables = []
        for part in range(3):
            ok = np.isin(data["box"][:, 5], group) & (stage == part)
            tables.append({k: a[ok] for k, a in data.items()})
        supports = [len(np.unique(z["frame"])) for z in tables]
        counts = [len(z["frame"]) for z in tables]
        for j in [0, 1]:
            row = {
                "levels": group,
                "axis": j,
                "frames": supports,
                "pairs": counts,
                "accepted": False,
            }
            details.append(row)
            if min(supports) < 8 or min(counts) < 24:
                row["reason"] = "insufficient_evidence"
                continue
            naive[ix, j], _ = estimate_coeff(k, tables[0], j, False)
            beta, gap = estimate_coeff(k, tables[0], j)
            if gap > 1.0e-7:
                raise ValueError("Nonzero mean drift")
            raw[ix, j] = beta
            trial = [gains(k, tables[1], j, beta * f) for f in STEPS]
            best = int(
                np.argmax([v["bound"] if v["peak"] <= 0.1 else -np.inf for v in trial])
            )
            confirm = gains(k, tables[2], j, beta * STEPS[best])
            accepted = trial[best]["pass"] and confirm["pass"]
            if accepted:
                out[ix, j] = beta * STEPS[best]
            row.update(
                selection=trial,
                chosen=best,
                witness=confirm,
                mean_drift=gap,
                accepted=accepted,
                reason="accepted" if accepted else "gain_not_verified",
            )
    return {
        "model": k,
        "source": source,
        "sha256": digest(shift.FILES[k]),
        "naive": naive.tolist(),
        "raw": raw.tolist(),
        "coeff": out.tolist(),
        "accepted": int(sum(r["accepted"] for r in details)),
        "decisions": details,
    }


def run():
    if (REPORT / "lock.json").exists():
        raise FileExistsError("Locked")
    for s in ["field", "real"]:
        for k in sorted(shift.FILES):
            r = fit(k, s)
            save(REPORT / "receipts" / f"{k}_contrast_{s}.json", r)
            print(s, k, r["accepted"], len(r["decisions"]), flush=True)


if __name__ == "__main__":
    run()
