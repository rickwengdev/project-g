"""Separate small, supervised target-domain calibration. Primary labels only."""

from __future__ import annotations

import hashlib

import numpy as np

from experiments.selective import peers
from experiments.selective.delta.fit import displacement

from ..common import digest, read, save
from . import calibrate as cal
from . import external as ext

BUDGETS = (16, 64)
ARMS = tuple(
    f"{method}{n}"
    for n in BUDGETS
    for method in ("direct", "direct_after", "peers_after")
)
PIN = ext.REPORT / "fewshot.json"


def ids(rows, s):
    return sorted(
        rows, key=lambda k: hashlib.sha256(f"9713492|{s}|{k}".encode()).digest()
    )


def offset(p, gt):
    b, valid = gt
    q = p[(p[:, 4] >= 0.4) & (p[:, 2:4] >= 1).all(1)].astype("d")
    i, j = peers.mutual(q, b[valid])
    t = displacement(q[i], b[valid][j])
    t[:, :2] /= q[i, 2:4]
    return t


def estimate(rows):
    t = np.concatenate(rows)
    if len(t) < 4:
        return None
    return np.median(t, axis=0)


def fit():
    if PIN.exists():
        raise FileExistsError(PIN)
    r, entries = ext.state("primary")
    proof = {"gate": digest(r.GATE), "method": digest(__file__), "domains": {}}
    for s in ext.SPLITS:
        frames = r.table(s)
        order = ids(frames, s)
        gt = r.ground_truth(s)
        direct = {}
        after = {}
        for k, e in entries.items():
            p = ext.load(r, k, s)
            raw = []
            adjusted = []
            for name in order[: max(BUDGETS)]:
                raw.append(offset(p[name], gt[name]))
                q = cal.apply(e, "worst4", p[name], frames[name]["wh"])
                adjusted.append(offset(q, gt[name]))
            direct[k] = {n: estimate(raw[:n]) for n in BUDGETS}
            after[k] = {n: estimate(adjusted[:n]) for n in BUDGETS}
        models = {}
        for k in entries:
            row = {}
            for n in BUDGETS:
                others = [
                    after[j][n] for j in peers.peers(k) if after[j][n] is not None
                ]
                y = np.median(others, axis=0) if len(others) >= 3 else None
                for a, v in [
                    ("direct", direct[k][n]),
                    ("direct_after", after[k][n]),
                    ("peers_after", y),
                ]:
                    row[a + str(n)] = {
                        "delta": [0.0] * 4 if v is None else v.tolist(),
                        "refused": v is None,
                    }
            models[k] = row
        proof["domains"][s] = {
            "n": len(order),
            "prefix_sha256": {
                str(n): hashlib.sha256("\n".join(order[:n]).encode()).hexdigest()
                for n in BUDGETS
            },
            "models": models,
        }
    save(PIN, proof, once=True)


def sealed():
    x = read(PIN)
    if x["gate"] != digest(ext.READERS["primary"].GATE) or x["method"] != digest(
        __file__
    ):
        raise ValueError("Stale domain calibration")
    return x["domains"]


def apply(p, action):
    d = np.asarray(action["delta"], "d")
    if not d.any():
        return p
    q = p.copy()
    w = p[:, 2:4].astype("d")
    new = w * np.exp(d[2:])
    q[:, :2] = p[:, :2] + d[:2] * w + 0.5 * (w - new)
    q[:, 2:4] = new
    return q


if __name__ == "__main__":
    fit()
