"""Exploratory, paired two-factor annotation audit. Existing outcomes stay read-only."""

from __future__ import annotations

import hashlib
import sys

import numpy as np

from . import analysis, dataset, metric, policies, predict, study
from .sources import DATA, HERE, REPORT, digest, read, seal

PLAN = HERE / "followup.json"
LOCK = REPORT / "followup_lock.json"
CACHE = DATA / "followup"
ALTS = ("sama", "rem")
CATS = list(dataset.COCO_IDS)
STAT = (
    "geometry_first",
    "geometry_last",
    "rest_first",
    "rest_last",
    "geometry",
    "rest",
    "interaction",
    "total",
)
VIEWS = ("stock", "update_minus_stock")


def spec():
    study.check()
    return {
        "study": digest(study.SEAL),
        "parent_result": digest(REPORT / "result.json"),
        "plan": digest(PLAN),
        "code": digest(__file__),
        "role": "Post hoc, on opened panels. Freeze precedes new reverse and reallocation scores only.",
    }


def check():
    if read(LOCK) != spec():
        raise ValueError("Source or plan drift")


def two_orders(uu, vu, uv, vv):
    g0, g1 = vu - uu, vv - uv
    r0, r1 = uv - uu, vv - vu
    g, r = 0.5 * (g0 + g1), 0.5 * (r0 + r1)
    np.testing.assert_allclose(g + r, vv - uu, atol=1e-10, rtol=0)
    np.testing.assert_allclose(g1 - g0, r1 - r0, atol=1e-10, rtol=0)
    return np.stack((g0, g1, r0, r1, g, r, g1 - g0, vv - uu))


def paired(u, v):
    """Return indices from a fresh implementation of the defined matching rule."""
    eligible = (
        (u[:, 5, None] == 0) & (v[None, :, 5] == 0) & (u[:, 4, None] == v[None, :, 4])
    )
    keep = eligible & (policies.iou(u, v) >= 0.50)
    ii, jj = np.where(keep & (keep.sum(1)[:, None] == 1) & (keep.sum(0)[None, :] == 1))
    return ii, jj


def shifts(a, b):
    return np.column_stack(
        (
            (b[:, :2] - a[:, :2] + 0.5 * (b[:, 2:4] - a[:, 2:4])) / a[:, 2:4],
            np.log(b[:, 2:4] / a[:, 2:4]),
        )
    )


def move(x, theta):
    if theta.shape != (len(x), 4) or not np.isfinite(theta).all():
        raise ValueError("Invalid four-vectors")
    y = x.copy()
    y[:, 2:4] = x[:, 2:4] * np.exp(theta[:, 2:4])
    y[:, :2] = x[:, :2] + theta[:, :2] * x[:, 2:4] + 0.5 * (x[:, 2:4] - y[:, 2:4])
    return y


def swap(base, other):
    i, j = paired(base, other)
    forward = base.copy()
    reverse = other.copy()
    forward[i, :4] = other[j, :4]
    reverse[j, :4] = base[i, :4]
    np.testing.assert_array_equal(forward, policies.replace(base, other)[0])
    np.testing.assert_array_equal(reverse, policies.replace(other, base)[0])
    return i, j, reverse


def pairs_at(sets, s, alt):
    ptr = 0
    indices = []
    original = []
    transfer = []
    reverse = []
    for k in sorted(dataset.split()[s]):
        u, v = sets["coco"][k], sets[alt][k]
        i, j, rev = swap(u, v)
        original.append(u)
        reverse.append(rev)
        indices.append(i + ptr)
        ptr += len(u)
        transfer.append(shifts(u[i], v[j]))
    a = metric.stack(original)
    ix = np.concatenate(indices)
    q = np.vstack(transfer)
    return a, ix, q, metric.stack(reverse)


def convention(calib, minimum):
    a, ix, theta, _ = calib
    codes = a[1][ix, 4].astype(int)
    med = np.median(theta, axis=0)
    matrix = np.tile(med, (91, 1))
    freq = np.bincount(codes, minlength=91)
    for c in CATS:
        if freq[c] >= minimum:
            matrix[c] = np.median(theta[codes == c], axis=0)
    return (
        med,
        matrix,
        {
            "n": len(theta),
            "global": med.tolist(),
            "fallback": int(sum(freq[CATS] < minimum)),
            "support": freq[CATS].tolist(),
            "class_delta": matrix[CATS].tolist(),
        },
    )


def groups(z):
    code = z[:, 4].astype(int) * 3 + np.searchsorted(
        [32**2, 96**2], z[:, 2] * z[:, 3], side="right"
    )
    return [np.flatnonzero(code == k) for k in np.unique(code)]


def permute(rng, strata, n):
    order = np.arange(n)
    for idx in strata:
        order[idx] = rng.permutation(idx)
    return order


def create_inputs(sets, s, alt, calib, plan):
    a, ix, q, rev = pairs_at(sets, s, alt)
    expected = read(REPORT / f"geometry_{s}.json")["pairs"][alt]["matches"]
    if len(ix) != expected:
        raise ValueError("Changed matching")
    ref = a[1][ix]
    med, matrix, _fit = calib
    bins = groups(ref)
    rng = np.random.default_rng([plan["seed"], study.PANELS.index(s), ALTS.index(alt)])

    def policy(d):
        buf = a[1].copy()
        buf[ix] = move(ref, d)
        return a[0], buf, a[2]

    policies_gt = [
        policy(np.broadcast_to(med, q.shape)),
        policy(matrix[ref[:, 4].astype(int)]),
    ]
    for _ in range(plan["replays"]):
        order = permute(rng, bins, len(ix))
        policies_gt.append(policy(q[order]))
    nonzero = abs(q).max(axis=1) > 1e-8
    meta = {
        "matches": len(ix),
        "strata": len(bins),
        "singleton_matches": sum(len(h) == 1 for h in bins),
        "nonzero_vectors": int(nonzero.sum()),
        "median_abs_vector": np.median(abs(q), axis=0).tolist(),
    }
    return rev, policies_gt, meta


def execute():
    check()
    plan = read(PLAN)
    catalog = study.check()["within"]
    sets = {k: dataset.source(k)[1] for k in dataset.FILES}
    fits = {
        k: convention(pairs_at(sets, "calibration", k), plan["classes_min_matches"])
        for k in ALTS
    }
    CACHE.mkdir(exist_ok=True, parents=True)
    seal(
        REPORT / "followup_fits.json",
        {"lock": digest(LOCK), "matches": {k: f[-1] for k, f in fits.items()}},
    )
    for s in study.PANELS:
        ids = sorted(dataset.split()[s])
        w = study.draw(s, len(ids))
        verify = read(REPORT / f"geometry_{s}.json")
        if hashlib.sha256(w.tobytes()).hexdigest() != verify["weights"]:
            raise ValueError("Wrong draws")
        for alt in ALTS:
            rev, targets, meta = create_inputs(sets, s, alt, fits[alt], plan)
            reverse_gt = np.split(rev[1], rev[0][1:-1])
            for k in catalog:
                p = CACHE / f"{s}_{alt}_{k}.npz"
                marker = p.with_suffix(".json")
                identity = {
                    "lock": digest(LOCK),
                    "key": k,
                    "panel": s,
                    "alt": alt,
                    "evidence": digest(REPORT / "evidence" / f"{s}_{k}.json"),
                }
                if marker.exists():
                    old = read(marker)
                    if old["identity"] != identity or old["hash"] != digest(p):
                        raise ValueError("Stale new cell")
                    continue
                pred = predict.outputs(k)
                base = [pred[i] for i in ids]
                theta = read(REPORT / "fitted" / f"{k}.json")["fit"]["delta"]
                summary = {}
                errors = []
                for arm, rows in (
                    ("stock", base),
                    ("update", policies.action(base, theta)),
                ):
                    obj = metric.Response(rows, CATS)
                    values = obj.run(rev, w, CATS)
                    gold = metric.official(rows, reverse_gt, CATS)
                    np.testing.assert_allclose(values[:, 0], gold, rtol=0, atol=1e-8)
                    errors.append(float(abs(values[:, 0] - gold).max()))
                    summary[arm] = values.mean(2)
                    summary[arm + "_class"] = values[:, 0]
                    if arm == "stock":
                        summary["replay"] = np.array(
                            [obj.run(t, w[:1], CATS, (0.75,)).mean() for t in targets]
                        )
                with p.with_suffix(".part").open("wb") as f:
                    np.savez_compressed(f, **summary)
                p.with_suffix(".part").replace(p)
                seal(
                    marker,
                    {
                        "identity": identity,
                        "hash": digest(p),
                        "max_err": errors,
                        "meta": meta,
                    },
                )
                print("reverse, 66 controls", s, alt, k, flush=True)


def read_one(s, alt, k):
    path = CACHE / f"{s}_{alt}_{k}.npz"
    rec = read(path.with_suffix(".json"))
    if rec["identity"] != {
        "lock": digest(LOCK),
        "key": k,
        "panel": s,
        "alt": alt,
        "evidence": digest(REPORT / "evidence" / f"{s}_{k}.json"),
    } or rec["hash"] != digest(path):
        raise ValueError("Evidence mismatch")
    with np.load(path, allow_pickle=False) as samples:
        scores = {key: samples[key] for key in samples.files}
    original, _ = study.records(k, s)
    cells = []
    for arm in ("stock", "update"):
        uv = scores[arm]
        np.testing.assert_allclose(
            uv[:, 0], scores[arm + "_class"].mean(-1), rtol=0, atol=1e-10
        )
        cells.append(
            two_orders(
                original[arm, "coco"],
                original[arm, alt + "_geom"],
                uv,
                original[arm, alt],
            )
        )
    replay = scores["replay"] - original["stock", "coco"][1, 0]
    if replay.shape != (2 + read(PLAN)["replays"],) or not np.isfinite(replay).all():
        raise ValueError("Control count")
    return np.stack([cells[0], cells[1] - cells[0]]), replay, rec, scores


def replay_stats(r):
    x = r[2:]
    return {
        "global": float(r[0]),
        "by_class": float(r[1]),
        "shuffled_mean": float(x.mean()),
        "shuffled_q05_q95": np.quantile(x, [0.05, 0.95]).tolist(),
    }


def collect():
    check()
    roster = study.check()["within"]
    errs = []
    observed = {}
    means = []
    for alt in ALTS:
        tab = {}
        parts = []
        play = []
        for s in study.PANELS:
            per = {}
            curves = []
            controls = []
            for k in roster:
                value, r, meta, scores = read_one(s, alt, k)
                curves.append(value)
                controls.append(r)
                errs.extend(meta["max_err"])
                per[k] = {
                    "evidence": meta["hash"],
                    "uv": {a: scores[a][:, 0].tolist() for a in ("stock", "update")},
                    "values": value[..., 0].tolist(),
                    "controls": r.tolist(),
                }
            avg = np.mean(curves, axis=0)
            rep = np.mean(controls, axis=0)
            parts.append(avg)
            play.append(rep)
            tab[s] = {
                "counts": meta["meta"],
                "models": per,
                "values": avg[..., 0].tolist(),
                "controls": replay_stats(rep),
            }
        tab["controls"] = replay_stats(np.mean(play, axis=0))
        means.append(np.mean(parts, axis=0))
        observed[alt] = tab
    values = np.stack(means)
    c = analysis.simultaneous(values)
    se = values[..., 1:].std(-1, ddof=1)
    for i, alt in enumerate(ALTS):
        pooled = {}
        for j, view in enumerate(VIEWS):
            for h, cut in enumerate(study.TARGETS):
                t = values[i, j, :, h, 0]
                span = c * se[i, j, :, h]
                pooled[f"{view}_{cut}"] = {
                    name: [float(x), float(x - y), float(x + y)]
                    for name, x, y in zip(STAT, t, span, strict=True)
                }
        observed[alt]["equal_panel"] = pooled
    output = {
        "scope": "Descriptive only. Supplemental simultaneous intervals on the fixed roster mean. Permutation quantiles are not sampling intervals.",
        "lock": digest(LOCK),
        "fit": digest(REPORT / "followup_fits.json"),
        "axes": [VIEWS, STAT, study.TARGETS],
        "summary": ["estimate", "lower", "upper"],
        "critical": c,
        "family_size": int(se.size),
        "draws": study.DRAWS,
        "official_cells": len(errs) * 160,
        "max_official_error": max(errs),
        "results": observed,
    }
    seal(REPORT / "factorial.json", output)
    print("paired aggregates", len(errs) * 160, "checks", max(errs), flush=True)


if __name__ == "__main__":
    command = sys.argv[1]
    if command == "freeze":
        if LOCK.exists() or CACHE.exists() or (REPORT / "factorial.json").exists():
            raise FileExistsError("Cannot seal after follow-up computation")
        seal(LOCK, spec())
    elif command == "run":
        execute()
        collect()
    elif command == "collect":
        collect()
    else:
        raise ValueError("Choose freeze/run/collect")
