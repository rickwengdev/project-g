"""Distinguish spatial ranking, cross-frame calibration, floor clipping and AP binning."""

from __future__ import annotations

import numpy as np
from scipy.special import expit, logit

from experiments.frontier.wider_ap import annotations
from experiments.selective.explore import warm
from experiments.selective.public import pg_metrics as pg
from experiments.selective.public import results

from ...common import digest, read, save
from . import capture, operator

NAMES = (
    "source",
    "within_frame",
    "floor",
    "unclipped",
    "global_order",
    "pivot",
    "soft25",
    "soft50",
    "soft75",
)
RESULT = capture.REPORT / "order.json"


def exact(scores, flags, total):
    ranking = np.argsort(-scores, kind="stable")
    t = pg.matrix(flags[ranking])
    cum = t.cumsum(0)
    ends = np.flatnonzero(np.r_[np.diff(scores[ranking]) != 0.0, True])
    denominator = cum[ends, :3]
    hits = cum[ends, 3:]
    precision = hits / denominator.clip(1)
    envelope = np.maximum.accumulate(precision[::-1], axis=0)[::-1]
    return (
        100
        * np.sum(np.diff(np.vstack([np.zeros(3), hits]), axis=0) * envelope, axis=0)
        / total
    )


def outcomes(rows, gt, sampler, counts, *, shifted=False):
    joined = np.concatenate(rows)
    e, _ = pg.evidence(rows, list(gt.values()), list(map(len, rows)))
    values = joined[:, 4].copy()
    if shifted:
        # The same binning as normal, no hard threshold in the score. A
        # positive affine transform leaves the normalized bin boundaries unchanged.
        e["scores"] = e["scores"].astype("d")
    flags = e["flags"]
    t = counts.sum(0)
    whole = np.stack([exact(values, flags[:, q], t) for q in range(2)])
    curves = 100 * np.stack([sampler.sample(e, i) for i in (50, 75)], axis=1)
    return (
        whole,
        curves,
        {
            "min": float(values.min()),
            "max": float(values.max()),
            "unique": len(np.unique(values)),
            "n": len(values),
            "at_floor": int((values == np.float32(0.0500001)).sum()),
        },
    )


def rerank(cached, ratio, cfg):
    raw = np.concatenate(cached)
    s = raw[:, 4]
    x = np.concatenate(
        [operator.features(p, r) for p, r in zip(cached, ratio, strict=True)]
    )
    d = (x @ np.asarray(cfg["ranking"])).clip(-2.0, 2.0)
    z = logit(s.astype(float))
    base = z + d
    transformed = expit(base)
    monotone = np.empty_like(s)
    monotone[np.argsort(-base, kind="stable")] = np.sort(s)[::-1]
    manual = {
        "floor": transformed.clip(0.0500001, 0.999999),
        "unclipped": transformed,
        "global_order": monotone,
        "pivot": 0.05 + 0.95 * transformed,
        "soft25": 0.05 + 0.95 * expit(z + 0.25 * d),
        "soft50": 0.05 + 0.95 * expit(z + 0.50 * d),
        "soft75": 0.05 + 0.95 * expit(z + 0.75 * d),
    }
    result = {"source": cached}
    offsets = np.cumsum(list(map(len, cached)))[:-1]
    for arm, val in manual.items():
        b = raw.copy()
        b[:, 4] = val
        result[arm] = [
            a[np.argsort(-q, kind="stable")]
            for a, q in zip(
                np.split(b, offsets),
                np.split(
                    base
                    if arm not in ("soft25", "soft50", "soft75")
                    else z + d * int(arm[4:]) * 0.01,
                    offsets,
                ),
                strict=True,
            )
        ]
    result["within_frame"] = [
        operator.apply(p, r, cfg, confidence=1.0, preserve=True)
        for p, r in zip(cached, ratio, strict=True)
    ]
    return result


def main():
    names, counts = results.references()
    gt = annotations()
    shapes = warm.shapes()
    ratios = [640 / max(shapes[k]) for k in names]
    assert names == list(gt)
    sampler = pg.Sampler(names, counts, "event", operator_report_draws(), 331642)
    result = {}
    parent = read(capture.REPORT / "result.json")
    for k, v in read(operator.LOCK)["records"].items():
        with np.load(capture.old_path(k)) as z:
            originals = [z[name] for name in names]
        all_rows = rerank(originals, ratios, v["regression"])
        methods = {}
        curves = {}
        for a in NAMES:
            q, c, info = outcomes(
                all_rows[a], gt, sampler, counts, shifted=a == "unclipped"
            )
            curves[a] = c
            if a in ("source", "within_frame", "floor"):
                u = {"source": "source", "within_frame": "order", "floor": "rank"}[a]
                np.testing.assert_allclose(
                    c[0], parent["data"][k][u]["ap"], atol=1.0e-8, rtol=0.0
                )
            methods[a] = {
                "ap": c[0].tolist(),
                "global_integral": q.tolist(),
                "statistics": info,
            }
            print(
                k,
                a,
                np.round(c[0, 0], 4),
                np.round(q[0], 4),
                info["at_floor"],
                flush=True,
            )
        contrasts = {}
        for a, b in (
            ("floor", "source"),
            ("pivot", "source"),
            ("unclipped", "source"),
            ("floor", "unclipped"),
            ("global_order", "source"),
            ("within_frame", "source"),
            ("soft25", "source"),
            ("soft50", "source"),
            ("soft75", "source"),
        ):
            t = curves[a] - curves[b]
            contrasts[a + "-" + b] = {
                "values": t[0].tolist(),
                "bounds": np.quantile(t[1:], [0.025, 0.975], axis=0).tolist(),
            }
        result[k] = {"models": methods, "differences": contrasts}
    save(
        RESULT,
        {
            "source": digest(capture.REPORT / "result.json"),
            "code": digest(__file__),
            "results": result,
            "scope": "Post-hoc replay of fixed WIDER validation proposals. No new image or hyperparameter choice. Unclipped retains every already-emitted box including scores mapped below 0.05. Pivot maps the full unit interval into [.05,1]. Within_frame only changes association to scores inside a frame and does not reorder across frames. Global_integral integrates every unique score and counts ties as a group. Not a hidden benchmark.",
        },
        once=True,
    )


def operator_report_draws():
    return int(read(capture.REPORT / "result.json")["draws"])


if __name__ == "__main__":
    main()
