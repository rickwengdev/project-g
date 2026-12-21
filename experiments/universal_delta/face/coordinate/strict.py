"""Post-hoc familywise screen for simultaneous Easy, Medium and Hard improvements."""

from __future__ import annotations

import csv
import json

import numpy as np

from experiments.selective.public import pg_metrics, results

from ...common import digest, read, save
from .. import public_report as pub
from . import launch, prepare

PAIRS = (
    ("folded", "base"),
    ("relocated", "base"),
    ("folded", "constant4"),
    ("relocated", "constant4"),
)
EPS = 1.0e-8


def main():
    origin = read(prepare.REPORT / "results.json")
    names, counts = results.references()
    sampler = pg_metrics.Sampler(names, counts, "event", pub.DRAWS, pub.SEED)
    sup = np.zeros(pub.DRAWS)
    tests = {}
    for k, r in origin["models"].items():
        archive = pub.WORK / (k + ".npz")
        token = archive.with_suffix(".ok").read_text()
        if not token.endswith(digest(archive)):
            raise ValueError("Changed prior scores")
        with np.load(archive, allow_pickle=False) as q:
            values = {a: q[a] for a in ("base", "constant4")}
        root = launch.STORE / k
        proof = read(root / "record.json")
        if proof["lock"] != digest(prepare.LOCK):
            raise ValueError("Expected frozen coordinates")
        for a in ("folded", "relocated"):
            p = root / (a + ".npz")
            if proof["item"]["arms"][a]["sha"] != digest(p):
                raise ValueError("Changed evidence")
            raw = pg_metrics.unpack(p.read_bytes(), True)
            values[a] = 100 * np.stack(
                [sampler.sample(raw, j) for j in (50, 75)], axis=1
            )
        for arm, scores in values.items():
            np.testing.assert_allclose(scores[0], r[arm], atol=1.0e-9, rtol=0.0)
        for a, b in PAIRS:
            d = values[a] - values[b]
            scale = d[1:].std(0, ddof=1)
            z = abs(d[1:] - d[0]) / np.maximum(scale, EPS)
            sup = np.maximum(sup, z.max((1, 2)))
            tests.setdefault(a + "-" + b, {})[k] = {
                "effect": d[0].tolist(),
                "se": scale.tolist(),
                "pointwise": np.quantile(d[1:], [0.025, 0.975], axis=0).tolist(),
            }
        print("checked", k, flush=True)
    q = float(np.quantile(sup, 0.95))
    records = {}
    rows = []
    for name, data in tests.items():
        decisions = {}
        for k, v in data.items():
            d = np.array(v["effect"])
            lo = d - q * np.array(v["se"])
            hi = d + q * np.array(v["se"])
            v.update(lower=lo.tolist(), upper=hi.tolist())
            for j, endpoint in enumerate(("50", "75")):
                for slot, level in enumerate(("easy", "medium", "hard")):
                    rows.append(
                        [name, k, endpoint, level, d[j, slot], lo[j, slot], hi[j, slot]]
                    )
        for field in ("effect", "lower"):
            z = np.array([v[field] for v in data.values()]) > EPS
            decisions[field] = {
                "by_endpoint": z.sum(axis=0).tolist(),
                "all50": int(z[:, 0].all(1).sum()),
                "all75": int(z[:, 1].all(1).sum()),
                "all6": [k for k, t in zip(data, z, strict=True) if t.all()],
            }
        records[name] = decisions
        print(name, json.dumps(decisions), flush=True)
    file = prepare.REPORT / "strict.csv"
    with file.open("w", newline="") as dest:
        wr = csv.writer(dest)
        wr.writerow(
            ["contrast", "model", "iou", "difficulty", "effect_pp", "low", "high"]
        )
        wr.writerows(rows)
    save(
        prepare.REPORT / "strict.json",
        {
            "program": digest(__file__),
            "study": digest(prepare.REPORT / "results.json"),
            "csv": digest(file),
            "levels": ["easy", "medium", "hard"],
            "thresholds": [0.50, 0.75],
            "draws": pub.DRAWS,
            "seed": pub.SEED,
            "scope": "Exploratory 624-coordinate absolute max standardized bootstrap deviation band: 26 fixed weights by six metrics and four pre-specified contrasts for this analysis; no correction for previous model selection. Resampling unit is one of 61 WIDER event groups. A small tolerance of 1e-8 pp separates ties from positive estimates.",
            "critical": q,
            "counts": records,
            "estimates": tests,
        },
        once=True,
    )


if __name__ == "__main__":
    main()
