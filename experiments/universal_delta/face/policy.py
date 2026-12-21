"""Cross-family few-shot convention calibration. No confirm reader used in the fit."""

from __future__ import annotations

import hashlib
import sys

import numpy as np

from experiments.selective import peers
from experiments.selective.delta.fit import displacement

from .. import ambiguity, solver
from ..common import digest, save
from . import calibrate as cal
from . import external as ext
from . import fewshot

HERE = cal.HERE / "face" if (cal.HERE / "face").is_dir() else cal.HERE
PLAN = HERE / "policy_plan.json"
RULES = ext.REPORT / "policy_fit.json"
SLOPES = ("mean", "joint", "robust", "aspect", "size", "score")
ARMS = (
    "median1",
    "median4",
    "median16",
    "joint16",
    "median64",
    "direct_refit64",
    *(m + "64" for m in SLOPES),
)
CONTRASTS = ("base", "peers_after64", "mean64", "direct64")


def phi(p):
    w, h = p[:, 2].clip(1.0), p[:, 3].clip(1.0)
    return np.column_stack(
        (np.log(w / h) / 0.3, np.log(np.sqrt(w * h) / 64) / 1.5, (p[:, 4] - 0.7) / 0.3)
    ).clip(-2.5, 2.5)


def shift(p, vector):
    if not len(p):
        return p
    x = p[:, :2].astype("d")
    w = p[:, 2:4].astype("d")
    q = p.copy()
    size = w * np.exp(vector[..., 2:])
    q[:, :2] = x + vector[..., :2] * w + 0.5 * (w - size)
    q[:, 2:4] = size
    return q


def move(p, rule):
    d = np.array(rule["anchor"], float)
    if "slope" in rule:
        s = phi(p.astype("d")) - np.asarray(rule["center"])
        d = d + np.clip(s @ np.asarray(rule["slope"]), -0.12, 0.12)
    return shift(p, d)


def matches(points, gt, d):
    blocks = []
    for i, (p, (box, mask)) in enumerate(zip(points, gt, strict=True)):
        x = p[(p[:, 4] >= 0.4) & (p[:, 2:4] >= 1.0).all(1)].astype("d")
        pick, target = peers.mutual(shift(x, d), box[mask])
        if not len(pick):
            continue
        q = x[pick]
        z = displacement(q, box[mask][target])
        z[:, :2] /= q[:, 2:4]
        blocks.append((i, phi(q), z))
    return blocks


def fit_donor(points, gt, n):
    rows = matches(points[:n], gt[:n], np.zeros(4))
    minimum = 4 if n >= 16 else 1
    if sum(len(b[2]) for b in rows) < minimum:
        return None
    first = np.median(np.vstack([b[2] for b in rows]), axis=0)
    second = matches(points[:n], gt[:n], first)
    if sum(len(b[2]) for b in second) >= minimum:
        rows = second
    x = np.vstack([t[1] for t in rows])
    z = np.vstack([t[2] for t in rows])
    w = np.concatenate([np.full(len(a), 1 / (len(rows) * len(a))) for _, a, _ in rows])
    return {
        "first": first,
        "anchor": np.median(z, axis=0),
        "x": x,
        "z": z,
        "weight": w,
        "frames": len(rows),
        "pairs": len(x),
    }


def directions(donors, anchor):
    center = np.median([d["weight"] @ d["x"] for d in donors], axis=0)
    moments = []
    for d in donors:
        x = d["x"] - center
        z = d["z"] - anchor
        z = z * np.minimum(1.0, 0.25 / np.linalg.norm(z, axis=1).clip(1.0e-12))[:, None]
        design = x.T * d["weight"]
        moments.append((design @ x + 0.15 * np.eye(3), design @ z))
    h, g = map(np.stack, zip(*moments, strict=True))
    metric = h.mean(0)
    mean = solver.reference(h, g)
    joint = solver.solve(h, g)
    offsets = np.linalg.solve(np.linalg.cholesky(metric)[None], g - g.mean(0))
    radius = 0.5 * float(np.median(np.linalg.norm(offsets, axis=(1, 2))))
    guarded = ambiguity.solve(h, g, metric, radius)
    arms = {"joint": joint.delta, "mean": mean, "robust": guarded.delta}
    for j, k in enumerate(("aspect", "size", "score")):
        a = np.zeros_like(mean)
        a[j] = solver.solve(h[:, j : j + 1, j : j + 1], g[:, j : j + 1]).delta[0]
        arms[k] = a
    return (
        center,
        arms,
        {
            "radius": radius,
            "status": guarded.status,
            "feasible": guarded.lower,
            "error_upper": guarded.upper,
            "threshold": [guarded.threshold.lower, guarded.threshold.upper],
            "fit_lower": joint.lower,
            "fit_upper": joint.upper,
            "fit_status": joint.status,
        },
    )


def model_fit(key, tables):
    refs = peers.peers(key)
    audit = {}
    actions = {}
    for n, data in tables.items():
        supported = [k for k in refs if data[k] is not None]
        donors = [data[k] for k in supported]
        anchor = (
            np.median([d["anchor"] for d in donors], axis=0)
            if len(donors) >= 3
            else np.zeros(4)
        )
        actions["median" + str(n)] = {"anchor": anchor.tolist()}
        line = {
            "refs": supported,
            "observations": [[d["frames"], d["pairs"]] for d in donors],
        }
        if n >= 16:
            if len(donors) >= 3:
                center, motions, evidence = directions(donors, anchor)
                line["solver"] = evidence
            else:
                center = np.zeros(3)
                motions = {a: np.zeros((3, 4)) for a in SLOPES}
            for mode in SLOPES if n == 64 else ("joint",):
                actions[mode + str(n)] = {
                    "anchor": anchor.tolist(),
                    "center": center.tolist(),
                    "slope": motions[mode].tolist(),
                }
        audit[str(n)] = line
    return actions, audit


def pins():
    return {
        k: digest(p)
        for k, p in {
            "fit": __file__,
            "score": HERE / "policy_score.py",
            "plan": PLAN,
            "fewshot": fewshot.PIN,
            "primary": ext.REPORT / "primary.json",
            "solver": solver.__file__,
            "ambiguity": ambiguity.__file__,
        }.items()
    }


def fit():
    reader, entries = ext.state("primary")
    if RULES.exists() or (ext.REPORT / "confirm.json").exists():
        raise FileExistsError("Previous scores or policy")
    original = fewshot.sealed()
    fitted = {}
    for s in ext.SPLITS:
        meta = reader.table(s)
        subset = fewshot.ids(meta, s)[:64]
        labels = reader.ground_truth(s)
        gt = [labels[z] for z in subset]
        tables = {n: {} for n in (1, 4, 16, 64)}
        direct = {}
        for n in (16, 64):
            if (
                hashlib.sha256("\n".join(subset[:n]).encode()).hexdigest()
                != original[s]["prefix_sha256"][str(n)]
            ):
                raise ValueError("Changed labels")
        for k, e in entries.items():
            loaded = ext.load(reader, k, s)
            raw = [loaded[z] for z in subset]
            direct[k] = fit_donor(raw, gt, 64)
            if k not in peers.REFERENCES:
                continue
            corrected = [
                cal.apply(e, "worst4", loaded[z], meta[z]["wh"]) for z in subset
            ]
            for n, records in tables.items():
                r = fit_donor(corrected, gt, n)
                records[k] = r
                if n in (16, 64):
                    ref = original[s]["models"][k]["direct_after" + str(n)]
                    if (r is None) != ref["refused"]:
                        raise ValueError("Support changed")
                    if r is not None:
                        np.testing.assert_allclose(
                            r["first"], ref["delta"], atol=1.0e-10
                        )
        fitted[s] = {}
        for k, e in entries.items():
            directions, audit = model_fit(k, tables)
            for r in audit.values():
                if any(entries[q]["family"] == e["family"] for q in r["refs"]):
                    raise ValueError("Sibling leakage")
            row = direct[k]
            directions["direct_refit64"] = {
                "anchor": ([0.0] * 4 if row is None else row["anchor"].tolist())
            }
            assert set(directions) == set(ARMS)
            fitted[s][k] = {"actions": directions, "audit": audit}
        print("fitted", s, len(fitted[s]), flush=True)
    save(
        RULES,
        {
            "stamp": pins(),
            "models": fitted,
            "primary": CONTRASTS,
            "arms": ARMS,
            "scope": "Post-primary supplement. Target-domain labels are used. Peer slopes never see the target or a sibling on the labeled frames. Direct re-fit is a separate supervised control.",
        },
        once=True,
    )


if __name__ == "__main__":
    if sys.argv[1] == "fit":
        fit()
    else:
        raise ValueError("Use fit")
