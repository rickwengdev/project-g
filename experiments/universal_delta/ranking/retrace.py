"""Descriptive concordance of all 325 detector pair changes, two panels."""

from __future__ import annotations

import csv
from itertools import combinations

import numpy as np

from ..common import digest, read, save
from . import revision as rev

POLICIES = ("revised", "geometry", "rounded", "minus1", "plus1", "old_all")


def intervals(stage, s, i, j):
    r, entries = rev.ext.state(stage)
    gt, _ = rev.labels(s, r.ground_truth(s))
    w = rev.st.grouped_weights(r.scene_ids(s), read(rev.PLAN)["seed"] + i * 2 + j)
    keys = sorted(entries)
    output = []
    for k in keys:
        p = rev.ext.load(r, k, s)
        output.append(
            np.stack([rev.score.distributions(p, gt[a], w) for a in POLICIES[:2]])
        )
    return np.stack(output)


def main():
    if read(rev.LOCK) != rev.pins():
        raise ValueError("Revision study changed")
    previous = read(rev.study.REPORT / "revision.json")
    keyset = sorted(rev.cal.KEYS)
    names = [a + " / " + b for a, b in combinations(keyset, 2)]
    ids = np.triu_indices(len(keyset), k=1)
    z = np.zeros(rev.st.N)
    data = {}
    for i, stage in enumerate(("primary", "confirm")):
        for j, s in enumerate(rev.SOURCES):
            print(stage, s, flush=True)
            obs = intervals(stage, s, i, j)
            values = previous["results"][stage + "_" + s]["absolute"]
            q = np.array([[values[arm][k] for arm in POLICIES] for k in keyset])
            np.testing.assert_allclose(q[:, :2], obs[:, :, :, 0], rtol=0.0, atol=1.0e-8)
            samples = obs[ids[0]] - obs[ids[1]]
            sd = samples[:, :, :, 1:].std(-1, ddof=1)
            deviations = (
                abs(samples[:, :, :, 1:] - samples[:, :, :, :1])
                / sd.clip(1.0e-10)[:, :, :, None]
            )
            z = np.maximum(z, deviations.max((0, 1, 2)))
            data[s, stage] = (q[ids[0]] - q[ids[1]], sd)
    cutoff = np.quantile(z, 0.95)
    report = {}
    out = []
    for s in rev.SOURCES:
        stats = {}
        for j, metric in enumerate(("50", "75")):
            first, second = (
                data[s, stage][0][:, :, j] for stage in ("primary", "confirm")
            )
            significant = []
            for k, r in zip(("primary", "confirm"), [first, second], strict=True):
                e = data[s, k][1][:, :, j]
                significant.append(
                    (abs(r[:, :2]) > np.maximum(cutoff * e, rev.EPS)).all(1)
                )
            stable_policy = []
            for p in [1, 2, 3, 4, 5]:
                a, b = rev.signs(first[:, [0, p]]), rev.signs(second[:, [0, p]])
                changed = (a[:, 0] * a[:, 1] < 0) & (b[:, 0] * b[:, 1] < 0)
                replicated = changed & (a[:, 0] == b[:, 0])
                meaningful = replicated & (
                    np.minimum(abs(first[:, [0, p]]), abs(second[:, [0, p]])).min(1)
                    >= 1.0
                )
                v = {
                    "both_changed": int(changed.sum()),
                    "same_reversal": int(replicated.sum()),
                    "same_reversal_material": int(meaningful.sum()),
                }
                if p == 1:
                    v["joint_band_primary"] = int(
                        (significant[0] & (a[:, 0] * a[:, 1] < 0)).sum()
                    )
                    v["joint_band_confirm"] = int(
                        (significant[1] & (b[:, 0] * b[:, 1] < 0)).sum()
                    )
                    v["verified_both"] = int(
                        (replicated & significant[0] & significant[1]).sum()
                    )
                    v["descriptive_pairs"] = [
                        names[u] for u in np.flatnonzero(meaningful)
                    ]
                stable_policy.append(v)
                for h, name in enumerate(names):
                    out.append(
                        [
                            s,
                            metric,
                            POLICIES[p],
                            name,
                            first[h, 0],
                            first[h, p],
                            second[h, 0],
                            second[h, p],
                            int(replicated[h]),
                            int(meaningful[h]),
                        ]
                    )
            stats[metric] = dict(zip(POLICIES[1:], stable_policy, strict=True))
            print(s, metric, stats[metric]["geometry"], flush=True)
        report[s] = stats
    f = rev.study.REPORT / "revision_pairs.csv"
    with f.open("w", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(
            [
                "source",
                "endpoint",
                "alternative",
                "pair",
                "first_revised",
                "first_other",
                "second_revised",
                "second_other",
                "consistent_flip",
                "margin_1",
            ]
        )
        writer.writerows(out)
    save(
        rev.study.REPORT / "same_pairs.json",
        {
            "scope": "Post-hoc after the distribution of flip counts had been inspected. Same reversal requires same two models and sign in each policy and both disjoint splits. Descriptive, not independent pairwise tests.",
            "previous": digest(rev.study.REPORT / "revision.json"),
            "code": digest(__file__),
            "csv": digest(f),
            "pairs": len(names),
            "comparisons": len(names) * 16,
            "critical": float(cutoff),
            "results": report,
        },
        once=True,
    )


if __name__ == "__main__":
    main()
