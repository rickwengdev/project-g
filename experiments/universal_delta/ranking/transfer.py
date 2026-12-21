"""Transfer immutable WIDER vertical translations to other box conventions."""

from __future__ import annotations

import sys
from fractions import Fraction as Q

import numpy as np

from experiments.selective import capture
from experiments.selective.cohorts import panels as older
from experiments.selective.reserve import panels as more
from experiments.selective.reserve import run
from experiments.selective.reserve import statistics as st

from ..common import digest, read, save
from ..face import external
from . import curve, events, report, study

PLAN = study.REPORT / "transfer_lock.json"
ARMS = (*study.ARMS[1:], "same_median", "same_grid", "same_nominal")
LAYOUT = ("historical", "reserve", "primary", "confirm")


def seal():
    save(
        PLAN,
        {
            "code": digest(__file__),
            "rank": study.lock(),
            "axis": "vertical",
            "arms": ARMS,
            "external": [digest(r.GATE) for r in external.READERS.values()],
            "scope": "Vertical only because horizontal is a universal abstention on WIDER calibration. Supplementary experiment specified after WIDER validation and older panels had been seen and before either complete external result. Never part of the original eight-test decision. No new training or choice on these panels. Each same_ control applies its own WIDER-only amplitude at precisely the three accepted weights, keeping all others unchanged. No oracle policy. Use a full continuum of common shifts from -0.5 to +0.5 vertical pixels per evaluation domain. Image or scene bootstrap intervals for the original annotation and the four matched-acceptance variants only. No confidence claim for these policy extrema.",
        },
        once=True,
    )


def load(stage):
    if stage == "historical":
        return older, lambda k, s: capture.read(k, s)[1]["base"]
    if stage == "reserve":
        data = run.opened()
        return more, lambda k, s: run.predictions(k, s, data["models"][k])[2]["base"]
    p, _ = external.state(stage)
    return p, lambda k, s: external.load(p, k, s)


def shifts(k, selector):
    all_actions = selector[k]["y"]["shifts"]
    active = bool(all_actions["robust"])
    return {
        a: all_actions[a.removeprefix("same_")]
        if active or not a.startswith("same_")
        else 0.0
        for a in ARMS
    }


def prepared(pred, gt):
    data = []
    for k in pred:
        box, mask = gt[k]
        if not len(box):
            # The external benchmark counts false positives on empty images.
            # Use a guaranteed nonmatching, ignored sentinel for the WIDER code.
            if np.any(pred[k][:, :2] < -1.0e6):
                raise ValueError("Unexpected location")
            box = np.array([[-2.0e6, -2.0e6, 1.0, 1.0]])
            mask = np.array([False])
        data.append((box, np.repeat(mask[:, None], 3, axis=1)))
    return data


def distribution(p, v, gt, w, iou):
    moved = {k: b.astype("d") for k, b in p.items()}
    for b in moved.values():
        b[:, 1] += v
    return 100 * st.measure(moved, gt, w, cut=iou / 100)


def paired(z):
    return {"pp": float(z[0]), "ci95": np.quantile(z[1:], [0.025, 0.975]).tolist()}


def panel(stage):
    if digest(__file__) != read(PLAN)["code"] or study.lock() != read(PLAN)["rank"]:
        raise ValueError("Study drift")
    sdata, loader = load(stage)
    selector = read(study.LOCK)["models"]
    summary = {}
    all_draws = []
    for j, s in enumerate(sdata.SPLITS):
        gt = sdata.ground_truth(s)
        seed = 622613 + LAYOUT.index(stage) * 10 + j
        if stage in ("historical", "reserve"):
            w = st.weights(len(gt), seed)
        else:
            w = st.grouped_weights(sdata.scene_ids(s), seed)
        by_iou = {}
        for iou in (50, 75):
            profiles = {a: {} for a in ARMS}
            draws = {
                a: np.zeros(len(w))
                for a in ("robust", "same_grid", "same_nominal", "same_median")
            }
            for k in report.FAMILIES:
                values = shifts(k, selector)
                pred = loader(k, s)
                if set(pred) != set(gt):
                    raise ValueError("Different photos")
                ordered = prepared(pred, gt)
                active = values["robust"] != 0.0
                if any(len(a) for a in pred.values()):
                    c = events.sweep(
                        list(pred.values()), ordered, axis=1, radius=2, iou=iou
                    )[0].scalar(2)
                else:
                    c = curve.Curve((Q(-2), Q(2)), np.zeros(3))
                baseline = distribution(pred, 0, gt, w if active else None, iou)
                np.testing.assert_allclose(c.at(Q(0)), baseline[0], rtol=0, atol=1.0e-8)
                for a, d in values.items():
                    paths = curve.difference(c.shifted(Q(d)), c, study.RADIUS)
                    profiles[a][k] = paths
                    if active and a in draws:
                        gain = distribution(pred, d, gt, w, iou) - baseline
                        np.testing.assert_allclose(
                            gain[0], paths.at(Q(0)), atol=1.0e-8, rtol=0
                        )
                        draws[a] += report.WEIGHTS[k] * gain
            out = {}
            for a, z in profiles.items():
                f = report.weighted(z, report.WEIGHTS)
                out[a] = {
                    "pp": float(f.at(0)),
                    "minimum": float(f.y.min()),
                    "maximum": float(f.y.max()),
                    "positive": sum(bool(x.at(0) > 1.0e-9) for x in z.values()),
                    "negative": sum(bool(x.at(0) < -1.0e-9) for x in z.values()),
                    "active_predictions": {
                        k: curve.stable(p)
                        for k, p in z.items()
                        if shifts(k, selector)["robust"]
                    },
                }
                if a in draws:
                    np.testing.assert_allclose(
                        draws[a][0], f.at(0), atol=1.0e-8, rtol=0
                    )
                    out[a]["paired"] = paired(draws[a])
            by_iou[str(iou)] = out
            all_draws.append((iou, draws))
            print(
                stage, s, iou, out["robust"]["pp"], out["robust"]["minimum"], flush=True
            )
        summary[s] = by_iou
    total = {}
    for iou in (50, 75):
        draws = {
            a: np.mean([d[a] for i, d in all_draws if iou == i], axis=0)
            for a in all_draws[0][1]
        }
        total[str(iou)] = {a: paired(z) for a, z in draws.items()}
        total[str(iou)].update(
            {
                "robust-" + a: paired(draws["robust"] - v)
                for a, v in draws.items()
                if a != "robust"
            }
        )
    save(
        study.REPORT / ("transfer_" + stage + ".json"),
        {"lock": digest(PLAN), "macro": total, "domains": summary},
        once=True,
    )


if __name__ == "__main__":
    if sys.argv[1] == "seal":
        seal()
    else:
        for a in sys.argv[1:]:
            panel(a)
