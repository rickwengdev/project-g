"""Exact finite shared-policy extrema and class review replay on held-out B."""

from __future__ import annotations

import csv
import sys
import time
from itertools import product

import numpy as np

from . import analysis, dataset, metric, policies, predict, study
from .sources import DATA, HERE, REPORT, digest, read, seal

EXTRA = REPORT / "supplement_lock.json"
PLAN = HERE / "envelope_plan.json"
AXES = ("center_x", "center_y", "width", "height")
BITS = np.array([[int(x) for x in row] for row in product("01", repeat=4)])
CLASSES = list(dataset.COCO_IDS)
ALTS = ("sama", "rem")
METRICS = ("from_A", "random", "frequency", "uncertainty", "disagreement", "oracle")


def spec():
    study.check()
    return {
        "parent": digest(study.SEAL),
        "method": digest(__file__),
        "plan": read(PLAN),
        "bits": BITS.tolist(),
        "axes": AXES,
        "scope": "Supplemental sensitivity, independent of the main decision.",
    }


def make_subset(coco, geom, bit):
    if not np.any(bit):
        return coco
    if np.all(bit):
        return geom
    out = coco.copy()
    for j in range(2):
        if bit[j] and bit[j + 2]:
            out[:, [j, j + 2]] = geom[:, [j, j + 2]]
        elif bit[j] or bit[j + 2]:
            src = geom if bit[j] else coco
            other = geom if bit[j + 2] else coco
            out[:, j + 2] = other[:, j + 2]
            out[:, j] = src[:, j] + 0.5 * (src[:, j + 2] - other[:, j + 2])
    return out


def geometry(old, alt):
    return [(a, policies.replace(a, b)[0]) for a, b in zip(old, alt, strict=True)]


def table(k, s, variants):
    path = DATA / "envelope" / (k + "_" + s + ".npz")
    sealfile = path.with_suffix(".ok")
    stamp = digest(EXTRA) + digest(REPORT / "evidence" / (s + "_" + k + ".json"))
    if sealfile.exists():
        if sealfile.read_text() != stamp + digest(path):
            raise ArithmeticError("Stale subset table")
        with np.load(path) as r:
            return {key: r[key] for key in r.files}
    t0 = time.monotonic()
    ids = sorted(dataset.split()[s])
    p = predict.outputs(k)
    base = [p[i] for i in ids]
    update = read(REPORT / "fitted" / (k + ".json"))["fit"]["delta"]
    weights = np.ones((1, len(ids)))
    _, reference = study.records(k, s)
    out = {}
    for arm, rows in [("stock", base), ("update", policies.action(base, update))]:
        response = metric.Response(rows, CLASSES)
        for policy, gt in variants.items():
            vals = np.stack(
                [
                    response.run(targets, weights, CLASSES, levels=(0.75,))[0, 0]
                    for targets in gt
                ]
            )
            for index, alias in [(0, "coco"), (-1, policy + "_geom")]:
                np.testing.assert_allclose(
                    vals[index],
                    reference["points"][arm + "_" + alias]["by_class"][1],
                    rtol=0,
                    atol=1.0e-9,
                )
            out[policy + "_" + arm] = vals
        truth = variants["sama"][0]
        labels = metric.state(response.p, truth, 0.75)
        _, all_rows, _ = response.p
        _, targets, _idx = truth
        valid = targets[:, 5] == 0
        freq = np.bincount(targets[valid, 4].astype(int), minlength=91)[CLASSES]
        hit = np.zeros(len(ids) * 91, dtype="i")
        unit = 91 * response.p[2] + all_rows[:, 5].astype(int)
        np.add.at(hit, unit[labels == 1], 1)
        out[arm + "_hits"] = hit.reshape(-1, 91)[:, CLASSES]
        score = np.bincount(
            all_rows[:, 5].astype(int),
            weights=1.0 - 2.0 * abs(all_rows[:, 4] - 0.5),
            minlength=91,
        )
        n = np.bincount(all_rows[:, 5].astype(int), minlength=91)
        out["uncertainty"] = score[CLASSES] / n[CLASSES].clip(1)
        out["frequency"] = freq
    path.parent.mkdir(exist_ok=True, parents=True)
    with path.with_suffix(".part").open("wb") as temp:
        np.savez_compressed(temp, **out)
    path.with_suffix(".part").replace(path)
    sealfile.write_text(stamp + digest(path))
    print("verified 16 policies", k, s, round(time.monotonic() - t0, 2), flush=True)
    return out


def bounds(old, new):
    if (
        old.ndim != 2
        or old.shape != new.shape
        or not old.size
        or not np.isfinite(old + new).all()
    ):
        raise ValueError("Need paired [rule,class] AP")
    d = new - old
    endpoint = d.mean(1)
    order = np.sign(endpoint[0])
    loss = order * d
    risk = loss[0] - np.min(loss, axis=0)
    if np.any(risk < 0.0):
        raise ArithmeticError("Negative risk")
    global_bounds = [float(endpoint.min()), float(endpoint.max())]
    lo = float(d.min(0).mean())
    hi = float(d.max(0).mean())
    decoupled = [
        float((new.min(0) - old.max(0)).mean()),
        float((new.max(0) - old.min(0)).mean()),
    ]
    if not (
        decoupled[0] - 1.0e-10 <= lo <= global_bounds[0] + 1.0e-10
        and global_bounds[1] - 1.0e-10 <= hi <= decoupled[1] + 1.0e-10
    ):
        raise ArithmeticError("Inconsistent extrema")
    return {
        "original": float(endpoint[0]),
        "substitution": float(endpoint[-1]),
        "global": global_bounds,
        "by_class": [lo, hi],
        "independent": decoupled,
        "global_scores": endpoint.tolist(),
        "lower_witness": d.argmin(0).tolist(),
        "upper_witness": d.argmax(0).tolist(),
        "risk": risk.tolist(),
        "sign_stable": bool(lo > analysis.EPS or hi < -analysis.EPS),
    }


def counts(risk, delta, ranks):
    """Restrict reviewed classes to the original; bound every unreviewed class separately."""
    x = np.asarray(risk)
    order = np.atleast_2d(ranks)
    n = len(x)
    if not np.array_equal(
        np.sort(order, axis=1), np.broadcast_to(np.arange(n), order.shape)
    ):
        raise ValueError("A class must appear just once")
    remaining = np.c_[np.sum(x[order], axis=1), np.sum(x) - np.cumsum(x[order], axis=1)]
    stable = abs(delta) - remaining / n > analysis.EPS
    return np.where(stable.any(1), np.argmax(stable, axis=1), n + 1)


def review(info, bank, key, perms):
    u, a, v, b = key
    first, second = info
    risk = np.array(second["risk"])
    left, right = bank[u], bank[v]
    np.testing.assert_array_equal(left["frequency"], right["frequency"])
    freq = left["frequency"]
    diff = abs(left[a + "_hits"] - right[b + "_hits"]).sum(0) / freq
    scores = {
        "from_A": np.array(first["risk"]),
        "frequency": freq,
        "uncertainty": 0.5 * (left["uncertainty"] + right["uncertainty"]),
        "disagreement": diff,
        "oracle": risk,
    }
    ranks = {t: np.argsort(-m, kind="stable") for t, m in scores.items()}
    price = {
        name: int(counts(risk, second["original"], ix)[0]) for name, ix in ranks.items()
    }
    dist = counts(risk, second["original"], perms)
    if price["oracle"] > min(*price.values(), int(dist.min())):
        raise ArithmeticError("Feasibility oracle violated")
    price["random"] = float(dist.mean())
    return {
        "counts": price,
        "random_q10_90": np.quantile(dist, [0.1, 0.9]).tolist(),
        "uncertain": bool(not second["sign_stable"]),
        "no_strict_sign": abs(second["original"]) <= analysis.EPS,
        "top_five_from_A": [CLASSES[i] for i in ranks["from_A"][:5]],
    }


def prepare(s):
    ids = sorted(dataset.split()[s])
    annotations = {k: [dataset.source(k)[1][i] for i in ids] for k in dataset.FILES}
    variants = {}
    for k in ALTS:
        rows = geometry(annotations["coco"], annotations[k])
        variants[k] = [
            metric.stack([make_subset(a, b, bit) for a, b in rows]) for bit in BITS
        ]
    return variants


def main(wait):
    if read(EXTRA) != spec():
        raise ValueError("Sensitivity plan drift")
    todo = set(study.check()["within"])
    banks = {s: {} for s in study.PANELS}
    targets = {s: prepare(s) for s in study.PANELS}
    while todo:
        ready = [
            k for k in sorted(todo) if all(study.complete(k, s) for s in study.PANELS)
        ]
        if not ready:
            if not wait:
                raise ValueError("Incomplete primary observations")
            time.sleep(15)
            continue
        for k in ready:
            for s in study.PANELS:
                banks[s][k] = table(k, s, targets[s])
            todo.remove(k)
    w, b, _, _ = study.pairs()
    rng = np.random.default_rng(read(PLAN)["seed"])
    perms = np.stack([rng.permutation(len(CLASSES)) for _ in range(1000)])
    output = {}
    entries = []
    for alt in ALTS:
        details = {}
        for tag, group in [("within", w), ("across", b)]:
            items = []
            for key in group:
                u, h, v, j = key
                values = [
                    bounds(d[u][alt + "_" + h], d[v][alt + "_" + j])
                    for d in banks.values()
                ]
                review_info = review(values, banks["B"], key, perms)
                items.append(
                    {
                        "pair": analysis.label(key),
                        "policies": dict(zip(study.PANELS, values, strict=True)),
                        "review": review_info,
                    }
                )
                for s, q in zip(study.PANELS, values, strict=True):
                    entries.append(
                        [
                            alt,
                            tag,
                            analysis.label(key),
                            s,
                            q["original"],
                            q["substitution"],
                            *q["global"],
                            *q["by_class"],
                            *q["independent"],
                        ]
                    )
            selected = [
                v["review"]["counts"]
                for v in items
                if v["review"]["uncertain"] and not v["review"]["no_strict_sign"]
            ]
            details[tag] = {
                "pairs": items,
                "both_stable": sum(
                    all(t["sign_stable"] for t in v["policies"].values()) for v in items
                ),
                "mean_reviewed_ambiguous_B": {
                    n: float(np.mean([r[n] for r in selected])) for n in METRICS
                }
                if selected
                else None,
                "ambiguous_B": len(selected),
            }
        output[alt] = details
    path = REPORT / "envelope.csv"
    with path.open("w", newline="") as f:
        wr = csv.writer(f, lineterminator="\n")
        wr.writerow(
            [
                "reference",
                "pair_type",
                "pair",
                "panel",
                "original",
                "substitution",
                "shared_global_min",
                "shared_global_max",
                "shared_class_min",
                "shared_class_max",
                "independent_min",
                "independent_max",
            ]
        )
        wr.writerows(entries)
    seal(
        REPORT / "envelope.json",
        {
            "plan": digest(EXTRA),
            "table": digest(path),
            "classes": CLASSES,
            "bit_order": AXES,
            "versions": BITS.tolist(),
            "results": output,
            "scope": "Finite 16 coordinate rules and 16^80 per-class combinations. No continuous certificate, annotation team claim or sampling inference. Review is a simulated class budget revealing the COCO rule, not active scene annotation.",
        },
    )


if __name__ == "__main__":
    if sys.argv[1] == "freeze":
        if EXTRA.exists() or (DATA / "envelope").exists():
            raise FileExistsError("Earlier evidence")
        seal(EXTRA, spec())
    elif sys.argv[1] == "run":
        main("--wait" in sys.argv)
    else:
        raise ValueError("Expected command")
