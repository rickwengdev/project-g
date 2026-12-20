"""Recompute every proof from raw calibration, then audit the resulting graph."""

import json
import sys
from itertools import islice, product

import numpy as np

from experiments.l4.build import audit

from .. import build, decision, external, models, peers, responses, target
from ..common import HERE, digest, save
from . import contrast, fit, law, shift

STUDIES = {**fit.METHODS, "contrast_field": "field", "contrast_real": "real"}
REPORT = shift.REPORT
LOCK = REPORT / "lock.json"
WORK = shift.LOCATION
MODELS = shift.FILES


def source_hashes():
    paths = [
        HERE / "transport" / f
        for f in [
            "contrast.json",
            "policy.json",
            "verify.py",
            "contrast.py",
            "shift.py",
            "fit.py",
            "law.py",
        ]
    ]
    paths.extend(
        HERE / p for p in ["external.py", "target.py", "frontier/yv2.py", "cert_yv2.py"]
    )
    return {str(f.relative_to(HERE)): digest(f) for f in paths}


def receipt(k, method):
    name = method if method in contrast.METHODS else fit.METHODS[method]
    return REPORT / "receipts" / f"{k}_{name}.json"


def check_contrast(k, s, r, deep=True):
    """Two independent reductions of the finite worst-case objective, then full replay."""
    if r["model"] != k or r["source"] != s or r["sha256"] != digest(MODELS[k]):
        raise ValueError("Receipt input does not match")
    groups = law.structure(k)[0]
    dim = (len(groups), 2, int(np.prod(law.data_layout(k))))
    beta = np.array(r["raw"], "d")
    if (
        beta.shape != dim
        or len(r["decisions"]) != 2 * len(groups)
        or not np.isfinite(beta).all()
    ):
        raise ValueError("Unexpected correction")
    verified = np.zeros(dim)
    n = 0
    for i, row in enumerate(r["decisions"]):
        g, j = divmod(i, 2)
        if row["levels"] != groups[g] or row["axis"] != j:
            raise ValueError("Group changed")
        if min(row["frames"]) < 8 or min(row["pairs"]) < 24:
            if row["accepted"] or row["reason"] != "insufficient_evidence":
                raise ValueError("Sparse group changed")
            continue
        if (
            len(row["selection"]) != len(fit.STEPS)
            or not 0 <= row["mean_drift"] <= 1.0e-7
        ):
            raise ValueError("Trial count or centering")
        merits = []
        for trial, a in enumerate([*row["selection"], row["witness"]]):
            data = np.asarray(a["per_frame"], "d")
            if (
                data.shape != (row["frames"][1 + (trial == len(fit.STEPS))], 3)
                or not np.isfinite(data).all()
            ):
                raise ValueError("Incorrect evidence")
            checks = []
            for bits, (bound, pivot) in zip(
                product((-1, 1), repeat=2), a["corners"], strict=True
            ):
                vals = data[:, 0] + data[:, 1:] @ (bits * fit.COMMON)
                b = peers.independent(vals, fit.BAND)
                if abs(bound - b) > 1.0e-11 or peers.lower(vals, fit.BAND)[1] != pivot:
                    raise ValueError("Robust bound")
                checks.append(bound)
            if min(checks) != a["bound"] or a["pass"] != (
                a["peak"] <= 0.1 and min(checks) > fit.FLOOR
            ):
                raise ValueError("Inconsistent bound")
            merits.append(min(checks) if a["peak"] <= 0.1 else -np.inf)
        ix = int(np.argmax(merits[:-1]))
        ok = row["selection"][ix]["pass"] and row["witness"]["pass"]
        if ix != row["chosen"] or ok != row["accepted"]:
            raise ValueError("Cannot verify acceptance")
        if ok:
            n += 1
            verified[g, j] = beta[g, j] * fit.STEPS[ix]
    if n != r["accepted"] or not np.array_equal(verified, r["coeff"]):
        raise ValueError("Action changed after verification")
    return not deep or json.loads(json.dumps(contrast.fit(k, s), allow_nan=False)) == r


def path(k, a):
    return WORK / "weights" / f"{k}_{a}.onnx"


def deploy(k, a, entry):
    if a == "base" or entry[a]["abstain"]:
        return MODELS[k]
    if a in decision.METHODS:
        return external.arm_file(k, a) if k == "yv2" else build.path(k, a)
    if a not in STUDIES:
        raise KeyError(a)
    return path(k, a)


def detect(k, p):
    return target.capture(k, p) if k == "yv2" else models.capture(k, p)


def old_entry(k, main):
    if k != "yv2":
        return main["models"][k]
    case = external.verify(k)
    return {
        "before": case["before"],
        "family": "YOLO-FaceV2",
        "theta": {a: case[a]["theta"] for a in decision.METHODS},
        **{
            a: {"abstain": case[a]["refused"], "cost": case[a]["cost"]}
            for a in decision.METHODS
        },
    }


def check(k, a, src, r, baseline, images):
    coeff = np.array(r["coeff"], "d")
    fn = fit.compile_model(k, coeff, path(k, a))
    if not coeff.any():
        if fn != src or digest(fn) != baseline["sha256"] or r["accepted"]:
            raise ValueError("Nonidentity refusal")
        return {"cost": baseline, "abstain": True, "changes": []}
    changes = audit(src, fn)
    cost = models.inspect(k, fn)
    for m in (
        "total_mac",
        "nodes",
        "conv",
        "matmul",
        "matmul_mac",
        "conv_mac",
        "convtranspose_mac",
    ):
        if baseline.get(m, 0) != cost.get(m, 0):
            raise ValueError("Deployment cost changed")
    net = detect(k, fn)
    same = diff = 0
    maxima = np.zeros(2)
    for raw, im in images:
        exp = law.replay(k, raw, 640 / max(im.shape[:2]), coeff)
        act = shift.replay(k, net(im))
        if len(exp) != len(act):
            diff += 1
            continue
        if not len(exp):
            continue
        err = abs(exp - act)
        maxima = np.maximum(maxima, [np.max(err[:, :4]), np.max(err[:, 4])])
        same += len(exp)
    if diff > 1 or not same or maxima[0] > 0.05 or maxima[1] > 0.0002:
        raise ValueError(("Cannot reproduce physical graph", k, a, diff, same, maxima))
    return {
        "cost": cost,
        "abstain": False,
        "changes": changes,
        "max_box_px": float(maxima[0]),
        "max_score": float(maxima[1]),
        "rows": same,
        "different_counts": diff,
    }


def prepare(k, main, batch):
    old = old_entry(k, main)
    src = MODELS[k]
    entry = {
        "family": old["family"],
        "before": old["before"],
        "methods": {},
        "files": source_hashes(),
    }
    if digest(src) != entry["before"]["sha256"]:
        raise ValueError("Source changed")
    for a in decision.METHODS:
        entry[a] = {
            "cost": old[a]["cost"],
            "abstain": old[a]["abstain"],
            "theta": old["theta"][a],
        }
        if digest(deploy(k, a, entry)) != old[a]["cost"]["sha256"]:
            raise ValueError("Legacy graph changed")
    images = None
    for a, s in STUDIES.items():
        p = receipt(k, a)
        r = json.loads(p.read_text())
        if a in contrast.METHODS:
            ok = check_contrast(k, s, r)
        else:
            ok = r["key"] == k and r["domain"] == s and fit.verify(r, deep=True)
        if not ok:
            raise ValueError(("Invalid verification", k, a))
        if images is None and r["accepted"]:
            base = shift.get(k, "real")
            images = [(base[name], img) for name, img in batch]
        entry[a] = check(k, a, src, r, entry["before"], images)
        entry[a].update(
            {"accepted": r["accepted"], "receipt": digest(p), "coeff": r["coeff"]}
        )
        if entry[a]["abstain"] != (r["accepted"] == 0):
            raise ValueError("An inactive coefficient changed deployment")
    del entry["methods"]
    save(WORK / "audits" / f"{k}.json", entry)
    print(k, [entry[a]["accepted"] for a in STUDIES], flush=True)


def verify_entries(entries):
    if set(entries) != set(MODELS):
        raise ValueError("Incomplete study")
    h = source_hashes()
    for k, e in entries.items():
        if e["files"] != h:
            raise ValueError(("Changed methods", k))
        for a in STUDIES:
            if digest(receipt(k, a)) != e[a]["receipt"]:
                raise ValueError(("Stale receipts", k, a))
        for a in ["base", *decision.METHODS, *STUDIES]:
            if (
                digest(deploy(k, a, e))
                != (e["before"] if a == "base" else e[a]["cost"])["sha256"]
            ):
                raise ValueError(("Changed graph", k, a))


def run():
    if LOCK.exists():
        raise FileExistsError(LOCK)
    main = build.verify()
    images = list(islice(responses.images("real"), 8))
    for k in sys.argv[1:] or sorted(MODELS):
        if (WORK / "audits" / f"{k}.json").exists() and not sys.argv[1:]:
            continue
        prepare(k, main, images)
    if sys.argv[1:]:
        return
    entries = {
        k: json.loads((WORK / "audits" / f"{k}.json").read_text())
        for k in sorted(MODELS)
    }
    verify_entries(entries)
    save(
        LOCK,
        {
            "main": digest(decision.LOCK),
            "yv2": digest(target.REPORT / "yv2" / "lock.json"),
            "eligible": main["eligible"],
            "models": entries,
            "files": source_hashes(),
        },
    )
    print("sealed", digest(LOCK), flush=True)


if __name__ == "__main__":
    run()
