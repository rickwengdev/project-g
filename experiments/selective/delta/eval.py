"""Out-of-frame development audit, fixed identities, scores and NMS."""

from __future__ import annotations

import json

import numpy as np

from experiments.single import dataset

from ..common import digest, save
from ..explore import compare, replicate, transfer
from ..reserve import statistics as st
from . import fit, solver

PAIRED = ("zero", "corrected", "affine4_plain", "affine4", "direct160")
SEED = 420635


def run():
    frozen = json.loads(fit.RULES.read_text())
    if (
        frozen["plan"] != digest(fit.PLAN)
        or frozen["solver"] != digest(solver.__file__)
        or frozen["calibration"] != digest(fit.__file__)
    ):
        raise ValueError("Correction rules have changed")
    old = transfer.REPORT / "replication.json"
    control = json.loads(old.read_text())
    manifest = json.loads(replicate.LOCK.read_text())
    rules = transfer.REPORT / "rules.json"
    if control["lock"] != digest(replicate.LOCK) or manifest["rules"] != digest(rules):
        raise ValueError("Invalid comparison manifest")
    prev = json.loads(rules.read_text())["models"]
    members = frozen["models"]
    keys = sorted(members)
    assert keys == manifest["models"] and len(keys) == 26
    families = {k: members[k]["family"] for k in keys}
    ids = replicate.frames()
    gt = {}
    labels = dataset.labels()
    for i in ids:
        b = labels[i]
        b = b[(b[:, 2:4] > 0).all(1)]
        gt[i] = (b[:, :4], b[:, 4] == 0)
    groups, ix = np.unique(
        [k.split("/", 1)[0] for k in sorted(gt)], return_inverse=True
    )
    w = st.weights(len(groups), SEED)[:, ix]
    methods = json.loads(fit.PLAN.read_text())["controls"]
    results = {}
    curves = {k: {} for k in keys}
    for k in keys:
        file = replicate.WORK / (k + ".npz")
        if digest(file) != control["models"][k]["sha"] or file.with_suffix(
            ".ok"
        ).read_text() != digest(replicate.LOCK) + digest(file):
            raise ValueError("Wrong prediction source")
        p = compare.read(file)
        assert list(p) == ids and prev[k]["weights"] == members[k]["weight"]
        tbl = members[k]["coeff"]
        results[k] = {}
        for a in methods:
            if a in tbl:
                pred = {i: fit.apply(x, tbl[a]) for i, x in p.items()}
                if any(not np.array_equal(pred[i][:, 4], p[i][:, 4]) for i in p):
                    raise ValueError("Changed membership or rank")
            else:
                pred = {i: transfer.translate(x, prev[k], a) for i, x in p.items()}
            values = np.stack(
                [
                    st.measure(pred, gt, w if a in PAIRED else None, cut=c)
                    for c in (0.5, 0.75)
                ]
            )
            if a not in tbl:
                np.testing.assert_allclose(
                    values[:, 0], control["models"][k]["ap"][a], rtol=0, atol=1.0e-9
                )
            results[k][a] = (100 * values[:, 0]).tolist()
            if a in PAIRED:
                curves[k][a] = 100 * values
        print(k, results[k]["affine4"], flush=True)

    def macro(q):
        return st.balanced(q, keys, families)

    per_family = {
        g: {
            a: np.mean(
                [results[k][a] for k in keys if families[k] == g], axis=0
            ).tolist()
            for a in methods
        }
        for g in sorted(set(families.values()))
    }
    summary = {
        a: macro({k: np.asarray(results[k][a]) for k in keys}).tolist() for a in methods
    }
    stats = {}
    for a in PAIRED[:-2] + ("direct160",):
        diff = macro({k: curves[k]["affine4"] - curves[k][a] for k in keys})
        comp = []
        for j in (0, 1):
            d = np.array([results[k]["affine4"][j] - results[k][a][j] for k in keys])
            comp.append(
                {
                    "delta_pp": float(diff[j, 0]),
                    "ci95_pp": np.quantile(diff[j, 1:], [0.025, 0.975]).tolist(),
                    "wins": int((d > 0).sum()),
                    "losses": int((d < 0).sum()),
                    "families_up": sum(
                        r["affine4"][j] > r[a][j] for r in per_family.values()
                    ),
                }
            )
        stats[a] = comp
    save(
        fit.REPORT / "development.json",
        {
            "scope": "Exploratory 512 WIDER training split images disjoint from calibration, not official val or a blinded external test. Equal within and then across families. Intervals conditional on fixed models and bins. No multiplicity adjustment.",
            "columns": ["AP50_pct", "AP75_pct"],
            "frames": len(ids),
            "event_groups": len(groups),
            "seed": SEED,
            "draws": st.N,
            "families": len(per_family),
            "files": len(keys),
            "control": digest(old),
            "program": digest(__file__),
            "rules": digest(fit.RULES),
            "summary": summary,
            "affine4_minus": stats,
            "per_family": per_family,
            "per_model": results,
        },
    )
    print(summary, flush=True)
    print(stats, flush=True)


if __name__ == "__main__":
    run()
