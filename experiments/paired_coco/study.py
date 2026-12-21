"""Freeze before labels are scored. Primary and diagnostic tables are separate."""

from __future__ import annotations

import hashlib
import itertools
import sys
import time
from importlib.metadata import version

import numpy as np

from . import dataset, metric, policies, predict, protocol
from .sources import DATA, HERE, REPORT, digest, read, seal

SEAL = REPORT / "score_lock.json"
DRAWS = 2000
ARMS = ("stock", "update", "expand")
TAGS = ("coco", "sama", "sama_geom", "rem", "rem_geom")
PANELS = ("A", "B")
TARGETS = ("AP50", "AP75")
RHO = 1.0e-8


def pins():
    spec = predict.validate()
    return {
        "design": digest(protocol.LOCK),
        "inventory": digest(dataset.AUDIT),
        "predict": digest(predict.PINS),
        "implementation": {
            name: digest(HERE / name)
            for name in (
                "metric.cpp",
                "metric.py",
                "policies.py",
                "study.py",
                "analysis.py",
            )
        },
        "reference": version("pycocotools"),
        "seed": spec["seed"],
        "draws": DRAWS,
        "tolerance": RHO,
        "details": "No test AP before this code seal. Measurements restricted to common supported classes (all 80 passed the pre-score inventory). Use the documented .10 pp material margin. Standardized simultaneous family includes 120 signed components. Supplementary +2% scale, annotations and cross-family gap matches cannot change the decision.",
    }


def freeze():
    if SEAL.exists() or (DATA / "evaluation").exists() or (REPORT / "fitted").exists():
        raise ValueError("Late freeze")
    seal(SEAL, pins())


def check():
    if pins() != read(SEAL):
        raise ValueError("Score protocol changed")
    return read(protocol.PLAN)


def draw(split, n):
    w = np.ones((DRAWS + 1, n), "d")
    w[1:] = np.random.default_rng(
        read(protocol.PLAN)["seed"] + PANELS.index(split)
    ).exponential(size=(DRAWS, n))
    if not np.isfinite(w).all() or w.min() <= 0.0:
        raise ValueError("Invalid multiplier")
    w.flags.writeable = False
    return w


def fit(key, p, calibration):
    names = sorted(dataset.split()["calibration"])
    rows = [p[i] for i in names]
    ref = [calibration[i] for i in names]
    record = policies.learn(rows, ref)
    cats = sorted(policies.supported(ref))
    baseline = metric.Response(rows, cats).run(
        metric.stack(ref), np.ones((1, len(rows))), cats
    )[1, 0]
    result = {
        "lock": digest(SEAL),
        "trace": digest(predict.REPORT / "predictions" / (key + ".json")),
        "fit": record,
        "calibration_ap75": float(baseline.mean()),
        "classes": len(cats),
    }
    seal(REPORT / "fitted" / (key + ".json"), result)
    return result


def complete(k, s):
    return (REPORT / "evidence" / (s + "_" + k + ".json")).exists()


def records(k, s):
    p = REPORT / "evidence" / (s + "_" + k + ".json")
    info = read(p)
    file = DATA / "evaluation" / (s + "_" + k + ".npz")
    if (
        info["lock"] != digest(SEAL)
        or info["predictions"] != digest(REPORT / "predictions" / (k + ".json"))
        or info["fit"] != digest(REPORT / "fitted" / (k + ".json"))
        or digest(file) != info["samples"]
    ):
        raise ValueError("Evidence mismatch")
    with np.load(file, allow_pickle=False) as archive:
        if set(archive.files) != {a + "_" + t for a in ARMS for t in TAGS}:
            raise ValueError("Missing comparison")
        return {(a, t): archive[a + "_" + t] for a in ARMS for t in TAGS}, info


def measure(k, s, prepared, rows, config):
    start = time.monotonic()
    gt, labels, cats, weights, signature = prepared
    raw = [rows[n] for n in sorted(dataset.split()[s])]
    claims = {}
    estimates = {}
    verification = {}
    for arm, theta in zip(
        ARMS,
        ([0.0] * 4, config["fit"]["delta"], [0.0, 0.0, np.log(1.02), np.log(1.02)]),
        strict=True,
    ):
        moved = policies.action(raw, theta)
        for x, y in zip(raw, moved, strict=True):
            if not np.array_equal(x[:, 4:], y[:, 4:]):
                raise ValueError("Changed rank, labels or proposals")
        candidate = metric.Response(moved, cats)
        for tag in TAGS:
            observed = candidate.run(
                labels[tag], weights[:1] if arm == "expand" else weights, cats
            )
            if arm in ("stock", "update") and tag in ("coco", "sama") or k == "xnano":
                official = metric.official(moved, gt[tag], cats)
                err = abs(observed[:, 0] - official)
                if err.max() > 1.0e-8:
                    raise ArithmeticError(
                        (k, s, arm, tag, "Official scorer mismatch", err.max())
                    )
                verification[arm + "_" + tag] = float(err.max())
            index = arm + "_" + tag
            claims[index] = {
                "mean": observed[:, 0].mean(1).tolist(),
                "by_class": observed[:, 0].tolist(),
            }
            estimates[index] = observed.mean(2)
    p = DATA / "evaluation" / (s + "_" + k + ".npz")
    p.parent.mkdir(parents=True, exist_ok=True)
    with p.with_suffix(".tmp").open("wb") as tmp:
        np.savez_compressed(tmp, **estimates)
    p.with_suffix(".tmp").replace(p)
    seal(
        REPORT / "evidence" / (s + "_" + k + ".json"),
        {
            "key": k,
            "panel": s,
            "lock": digest(SEAL),
            "predictions": config["trace"],
            "fit": digest(REPORT / "fitted" / (k + ".json")),
            "classes": cats,
            "resampling": signature,
            "points": claims,
            "samples": digest(p),
            "pycocotools_error": verification,
        },
    )
    print("verified", k, s, len(cats), round(time.monotonic() - start, 2), flush=True)


def score(keys, wait):
    spec = check()
    keys = keys or spec["within"]
    if not set(keys) <= set(spec["within"]):
        raise KeyError("Unexpected roster")
    collections = {k: dataset.source(k)[1] for k in dataset.FILES}
    prepared = {}
    for s in PANELS:
        ids = sorted(dataset.split()[s])
        gt, meta = policies.panels(ids, collections)
        cats = sorted(set.intersection(*(policies.supported(x) for x in gt.values())))
        if len(cats) != 80:
            raise ValueError("Expected common class support")
        w = draw(s, len(ids))
        sha = hashlib.sha256(w.tobytes()).hexdigest()
        prepared[s] = gt, {a: metric.stack(q) for a, q in gt.items()}, cats, w, sha
        seal(
            REPORT / ("geometry_" + s + ".json"),
            {"classes": cats, "policy": digest(SEAL), "weights": sha, "pairs": meta},
        )
    pending = [k for k in keys if not all(complete(k, s) for s in PANELS)]
    while pending:
        ready = [
            k for k in pending if (REPORT / "predictions" / (k + ".json")).is_file()
        ]
        if not ready:
            if not wait:
                raise FileNotFoundError(pending)
            time.sleep(12)
            continue
        for k in ready:
            print("processing", k, flush=True)
            pred = predict.outputs(k)
            cfg = fit(k, pred, collections["coco"])
            for s in PANELS:
                if not complete(k, s):
                    measure(k, s, prepared[s], pred, cfg)
            pending.remove(k)


def pairs():
    study = check()
    keys = study["within"]
    baseline = {
        k: read(REPORT / "fitted" / (k + ".json"))["calibration_ap75"] for k in keys
    }
    within = [(k, "stock", k, "update") for k in keys]
    between = [(a, "stock", b, "stock") for a, b in study["across"]]
    all_cross = [
        (a, "stock", b, "stock")
        for a, b in itertools.combinations(keys, 2)
        if protocol.family(a) != protocol.family(b)
    ]
    ordered = sorted(all_cross, key=lambda q: (abs(baseline[q[0]] - baseline[q[2]]), q))
    return within, between, ordered, baseline


if __name__ == "__main__":
    if sys.argv[1] == "freeze":
        freeze()
    elif sys.argv[1] == "score":
        score([x for x in sys.argv[2:] if x != "--wait"], "--wait" in sys.argv)
    else:
        raise ValueError("Specify freeze or score")
