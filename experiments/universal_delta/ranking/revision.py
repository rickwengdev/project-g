"""Separate geometry from missing labels for actual same-picture annotations."""

from __future__ import annotations

import sys
from collections import defaultdict

import numpy as np
from scipy.io import loadmat

from experiments.selective.finalset import assets
from experiments.selective.reserve import statistics as st

from ..common import digest, read, save
from ..face import calibrate as cal
from ..face import external as ext
from ..face import score
from . import study

PLAN = study.HERE / "revision_plan.json"
LOCK = study.REPORT / "revision_lock.json"
SOURCES = {
    "afw": (
        "anno2.mat",
        "1f93161048031ca062e7fd3c82d89702f3b25ecad0ee0980d0e8e43067b0cb66",
    ),
    "pascal": (
        "Annotations_Face_PASCALLayout_large.mat",
        "ffa6cac910cfc6b6c7afb2cd213d9174185a5478f82616889980e61becebd656",
    ),
}
EPS = 1.0e-8
PAIRS = (
    ("folded", "base"),
    ("constant4", "base"),
    ("worst4", "constant4"),
    ("y7", "scrfd34plain"),
    ("y7", "yunet"),
    ("scrfd34plain", "scrfd34"),
    ("consensus", "dynamic"),
)
ARMS = ("base", "folded", "constant4", "worst4")
FUSION = ("dynamic", "consensus")


def earlier(s):
    p = assets.DATA / SOURCES[s][0]
    if digest(p) != SOURCES[s][1]:
        raise ValueError("Other annotation bytes")
    if s == "afw":
        a = loadmat(p)["anno"]
        tables = {
            str(r[0].item()): np.stack([v.astype("d").reshape(4) for v in r[1][0]])
            for r in a
        }
    else:
        a = loadmat(p, simplify_cells=True)["Annotations"]
        tables = {r["imgname"]: r["objects"].astype("d").reshape(-1, 4) for r in a}
    n = (len(tables), sum(map(len, tables.values())))
    if n != {"afw": (205, 468), "pascal": (851, 1335)}[s]:
        raise ValueError("Unexpected legacy inventory")
    for b in tables.values():
        b[:, 2:] -= b[:, :2]
        b[:, :2] -= 1.0
        if not np.isfinite(b).all() or (b[:, 2:] <= 0).any():
            raise ValueError("Invalid old rectangle")
    return tables


def swap(old, revised):
    b, mask = revised
    result = b.copy()
    if not len(old) or not len(b):
        return result, np.empty((0, 6)), np.empty(0, dtype=int)
    p, t = old[:, :2], b[:, :2]
    a = np.maximum(p[:, None], t)
    z = np.minimum((p + old[:, 2:] + 1)[:, None], t + b[:, 2:] + 1)
    inter = np.maximum(z - a, 0.0).prod(2)
    agreement = inter / np.maximum(
        (old[:, 2:] + 1).prod(1)[:, None] + (b[:, 2:] + 1).prod(1) - inter, 1.0e-12
    )
    edges = agreement >= 0.45
    i, j = np.nonzero(
        edges & (edges.sum(0)[None] == 1) & (edges.sum(1)[:, None] == 1) & mask[None]
    )
    result[j] = old[i]
    displacement = old[i, :2] - b[j, :2] + 0.5 * (old[i, 2:] - b[j, 2:])
    relative = displacement / b[j, 2:]
    distance = np.abs(old[i] - b[j]).max(1)
    stats = np.column_stack(
        (relative, old[i, 2:] / b[j, 2:], agreement[i, j], distance)
    )
    return result, stats, j


def labels(s, gt):
    original = earlier(s)
    variants = {
        key: {}
        for key in ("revised", "geometry", "rounded", "minus1", "plus1", "old_all")
    }
    examples = []
    for name, (b, m) in gt.items():
        old = original[name]
        replaced, values, indices = swap(old, (b, m))
        examples.append(values)
        variants["revised"][name] = b, m
        variants["old_all"][name] = old, np.ones(len(old), bool)
        variants["geometry"][name] = replaced, m
        changed = np.any(replaced != b, axis=1)
        if changed[~m].any():
            raise ValueError("Changed ignored face")
        for a, sign in (("rounded", 0), ("minus1", -1), ("plus1", 1)):
            out = replaced.copy()
            if sign:
                out[indices, :2] += sign
            else:
                out[indices] = np.round(out[indices])
            variants[a][name] = out, m
    values = np.vstack(examples)
    return variants, {
        "images": len(gt),
        "valid": int(sum(m.sum() for _, m in gt.values())),
        "ignored": int(sum((~m).sum() for _, m in gt.values())),
        "old_all": sum(len(original[k]) for k in gt),
        "matched_valid": len(values),
        "changed": int((values[:, -1] > EPS).sum()),
        "median": np.median(values, axis=0).tolist(),
        "quantiles": np.quantile(values, [0.1, 0.9], axis=0).tolist(),
    }


def signs(t):
    return np.where(t > EPS, 1, np.where(t < -EPS, -1, 0))


def reversals(a, b):
    slots = np.triu_indices(len(a), 1)
    x = (a[:, None] - a[None, :])[slots]
    y = (b[:, None] - b[None, :])[slots]
    flip = signs(x) * signs(y) < 0
    return {
        "comparisons": len(flip),
        "changed": int(flip.sum()),
        "material": int((flip & (np.minimum(abs(x), abs(y)) >= 1.0)).sum()),
    }


def data(reader, entries, s):
    frames = reader.table(s)
    for k, e in entries.items():
        base = ext.load(reader, k, s)
        yield k, "base", base
        yield (
            k,
            "folded",
            ext.load(reader, k, s, "folded") if not e["refused"] else base,
        )
        for tag in ("constant4", "worst4"):
            yield (
                k,
                tag,
                {i: cal.apply(e, tag, x, frames[i]["wh"]) for i, x in base.items()},
            )
    for tag in FUSION:
        yield "fusion", tag, ext.load(reader, "fusion", s, tag)


def panel(reader, entries, s, seed):
    gt, meta = labels(s, reader.ground_truth(s))
    families = {k: e["family"] for k, e in entries.items()}
    keys = sorted(families)
    scorefile = read(ext.REPORT / (reader.stage + ".json"))["panels"][s]
    w = st.grouped_weights(reader.scene_ids(s), seed)
    totals = defaultdict(dict)
    rows = {policy: defaultdict(dict) for policy in gt}
    for k, tag, p in data(reader, entries, s):
        for pol, t in gt.items():
            dist = score.distributions(
                p, t, w if pol in ("revised", "geometry") else None
            )
            rows[pol][tag][k] = dist
            if pol == "revised":
                expected = (
                    scorefile["fusion"][tag]
                    if k == "fusion"
                    else scorefile["models"][k][tag]["ap"]
                )
                np.testing.assert_allclose(expected, dist[:, 0], atol=1.0e-8, rtol=0.0)
    shifts = {}
    for pol, r in rows.items():
        means = {a: st.balanced(r[a], keys, families) for a in ARMS}
        means.update({a: r[a]["fusion"] for a in FUSION})
        means.update(r["base"])
        totals[pol] = {k: v[:, 0].tolist() for k, v in means.items()}
        shifts[pol] = {a + "-" + b: means[a] - means[b] for a, b in PAIRS}
    effects = {}
    for i in (0, 1):
        top = {p: np.array([r["base"][k][i, 0] for k in keys]) for p, r in rows.items()}
        effects[str([50, 75][i])] = {
            name: reversals(top["revised"], x)
            for name, x in top.items()
            if name != "revised"
        }
    change = {}
    for a, b in PAIRS[:3]:
        rr = [
            np.array([p[a][k][:, 0] - p[b][k][:, 0] for k in keys])
            for p in (rows["revised"], rows["geometry"])
        ]
        change[a + "-" + b] = {
            "flips": np.sum(signs(rr[0]) * signs(rr[1]) < 0, axis=0).tolist(),
            "deltas": dict(zip(keys, np.stack(rr, axis=1).tolist(), strict=True)),
        }
    return {
        "meta": meta,
        "absolute": dict(totals),
        "all_pairs": effects,
        "interventions": change,
    }, shifts


def pins():
    return {
        "plan": digest(PLAN),
        "program": digest(__file__),
        "heads": digest(cal.LOCK),
        "sources": {s: list(t) for s, t in SOURCES.items()},
        "external": {k: digest(r.GATE) for k, r in ext.READERS.items()},
    }


def run():
    if read(LOCK) != pins():
        raise ValueError("Changed inputs")
    results = {}
    analyses = {}
    z = np.zeros(st.N)
    for j, key in enumerate(("primary", "confirm")):
        r, entries = ext.state(key)
        for i, s in enumerate(SOURCES):
            name = key + "_" + s
            print("start", name, flush=True)
            item, d = panel(r, entries, s, read(PLAN)["seed"] + j * 2 + i)
            pairs = {}
            for tag, full in d["revised"].items():
                diff = d["geometry"][tag]
                cells = {"revised": full, "geometry": diff, "change": diff - full}
                for row in cells.values():
                    scale = row[:, 1:].std(1, ddof=1)
                    z = np.maximum(
                        z,
                        np.max(
                            abs(row[:, 1:] - row[:, :1]) / scale.clip(1.0e-10)[:, None],
                            axis=0,
                        ),
                    )
                pairs[tag] = cells
            analyses[name] = pairs
            results[name] = item
    c = float(np.quantile(z, 0.95))
    for field, tests in analyses.items():
        output = {}
        for label, x in tests.items():
            items = {}
            for k, r in x.items():
                scale = r[:, 1:].std(1, ddof=1)
                items[k] = {
                    "estimate": r[:, 0].tolist(),
                    "lower": (r[:, 0] - c * scale).tolist(),
                    "upper": (r[:, 0] + c * scale).tolist(),
                }
            a, b = items["revised"], items["geometry"]
            items["strong_reversal"] = [
                bool(
                    (a["lower"][i] > 0 and b["upper"][i] < 0)
                    or (b["lower"][i] > 0 and a["upper"][i] < 0)
                )
                for i in (0, 1)
            ]
            output[label] = items
        results[field]["comparisons"] = output
        print(
            field,
            results[field]["meta"],
            results[field]["all_pairs"]["75"]["geometry"],
            flush=True,
        )
    save(
        study.REPORT / "revision.json",
        {
            "lock": digest(LOCK),
            "bootstrap": st.N,
            "simultaneous": c,
            "tests": len(analyses) * len(PAIRS) * 6,
            "scope": "One-to-one matched old boxes substituted into fixed valid revised positions without reselecting any prediction. Old vs revised file names identify annotation versions, not independent annotation teams. Descriptive after observing the same cohorts. Raw shift is old-substitution minus revised.",
            "results": results,
        },
        once=True,
    )


if __name__ == "__main__":
    if sys.argv[1] == "seal":
        if LOCK.exists() or (study.REPORT / "revision.json").exists():
            raise ValueError("Prior experiment")
        for k in SOURCES:
            earlier(k)
        save(LOCK, pins(), once=True)
    elif sys.argv[1] == "score":
        run()
    else:
        raise ValueError("Use seal or score")
