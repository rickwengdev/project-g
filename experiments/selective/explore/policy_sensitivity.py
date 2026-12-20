"""Exploratory intervention on evaluation rectangles only. No training or holdout access."""

from __future__ import annotations

import json

import numpy as np

from experiments.frontier.wider_ap import GRID, annotations, flags

from ..common import BASE, digest, save
from ..public.pg_metrics import bins
from . import evaluate as study
from . import global_control, one, warm

POLICIES = [("original", 0.0, 0.0, 1.0)]
POLICIES += [
    (f"{axis}{v:+g}px", v if axis == "x" else 0.0, v if axis == "y" else 0.0, 1.0)
    for axis in ("x", "y")
    for v in (-1.0, -0.5, 0.5, 1.0)
]
POLICIES += [(f"size{p:g}", 0.0, 0.0, p) for p in (0.95, 1.05)]
DRAWS = 4000
SEED = 342702


def modify(b, dx, dy, scale):
    """Retain every identity and ignore flag. Preserve malformed rectangles unmodified."""
    c = b.copy()
    ok = (b[:, 2:4] > 0).all(1)
    c[ok, :2] += np.array([dx, dy]) + 0.5 * (1.0 - scale) * b[ok, 2:4]
    c[ok, 2:4] *= scale
    return c


def hard_histograms(pred, gt, index, events, geometry):
    out = np.zeros((len(set(events.values())), len(GRID), 2))
    for k, (b, mask) in gt.items():
        p = pred[k]
        if not len(p) or not len(b):
            continue
        count, hit = flags(p, modify(b, *geometry), mask, min_iou=0.75)
        np.add.at(out[events[k]], index[k], np.column_stack((count[:, 2], hit[:, 2])))
    return out


def boot(h, mass, weights):
    result = []
    # Only bins observed in either channel affect the area. Same fixed 1000-bin protocol.
    hist = h[:, h.any(axis=(0, 2))]
    a = hist.reshape(len(h), -1)
    for start in range(0, len(weights), 128):
        w = weights[start : start + 128]
        counts = (w @ a).reshape(len(w), -1, 2)
        included, hits = counts.cumsum(1).transpose(2, 0, 1)
        prec = hits / included.clip(1.0)
        envelope = np.maximum.accumulate(prec[:, ::-1], axis=1)[:, ::-1]
        result.append((counts[:, :, 1] * envelope).sum(1) / (w @ mass))
    return np.concatenate(result) * 100


def main():
    gt = annotations()
    names = sorted({k.split("/")[0] for k in gt})
    events = {k: names.index(k.split("/")[0]) for k in gt}
    m = np.zeros(len(names))
    for k, (_, valid) in gt.items():
        m[events[k]] += valid[:, 2].sum()
    assert len(gt) == 3226 and len(names) == 61 and m.sum() == 31958
    draws = np.vstack(
        (
            np.ones(len(names)),
            np.random.default_rng(SEED).multinomial(61, np.full(61, 1 / 61), DRAWS),
        )
    )
    baseline = study.REPORT / "global_control.json"
    conf = json.loads(baseline.read_text())
    coef = conf["results"]["actual"]["dx_dy_logw_logh"]
    meta, net = study.params("single01")
    assert conf["network"] == meta["sha256"]
    shape = warm.shapes()
    src = warm.read("y7")
    assert set(gt) == set(src) == set(shape)
    ref, model = {}, {}
    for k, p in src.items():
        q = global_control.reproject(p, shape[k], True)
        ref[k] = global_control.transform(q, coef)
        model[k] = one.predict(q, *shape[k], net)["learned"]
        np.testing.assert_array_equal(ref[k][:, 4], p[:, 4])
        np.testing.assert_array_equal(model[k][:, 4], p[:, 4])
    flat = np.concatenate([src[k][:, 4] for k in gt])
    assert len(flat) == 52536
    index = dict(
        zip(
            gt,
            np.split(bins(flat), np.cumsum([len(src[k]) for k in gt])[:-1]),
            strict=True,
        )
    )
    rep = {}
    diff = []
    for name, *geom in POLICIES:
        a, b = (
            boot(hard_histograms(p, gt, index, events, geom), m, draws)
            for p in (ref, model)
        )
        d = b - a
        if name == "original":
            v = conf["results"]["actual"]
            assert abs(a[0] - 100 * v["global"]["75"]["hard"]) < 1.0e-8
            np.testing.assert_allclose(
                [d[0], *np.quantile(d[1:], [0.025, 0.975])],
                [
                    v["learned_minus_global_pp"]["75"]["hard"]["delta_pp"],
                    *v["learned_minus_global_pp"]["75"]["hard"]["ci95_pp"],
                ],
                atol=1.0e-8,
            )
        rep[name] = {
            "dx_dy_scale": geom,
            "global_pct": a[0],
            "learned_pct": b[0],
            "delta_pp": d[0],
            "paired_ci95_pp": np.quantile(d[1:], [0.025, 0.975]).tolist(),
        }
        diff.append(d)
        print(name, round(d[0], 4), flush=True)
    delta = np.stack(diff)
    q = float(np.quantile(abs(delta[:, 1:] - delta[:, 0:1]).max(0), 0.95))
    for r in rep.values():
        r["simultaneous_band_pp"] = [r["delta_pp"] - q, r["delta_pp"] + q]
    result = {
        "scope": "WIDER public development only. Post-hoc stress test. Artificial shifts of positive-size GT boxes including ignored ones, no clipping. They are not additional human annotations. No inference or parameter selection on new panels.",
        "fixed": "Actual reprojected Y7 predictions, learned minus four-parameter control, all 52536 scores/ranks fixed. Hard AP75, inclusive overlap. Resample 61 event groups jointly using fixed full-sample score thresholds.",
        "resamples": DRAWS,
        "seed": SEED,
        "events": len(names),
        "frames": len(gt),
        "faces": int(m.sum()),
        "unmodified_bad_rectangles": sum(
            int((b[:, 2:4] <= 0).any(1).sum()) for b, _ in gt.values()
        ),
        "simultaneous": "Exploratory maximum absolute centered deviation across 11 conditions (95th percentile). No adjustment for past model selection.",
        "code": digest(__file__),
        "inputs": {
            "y7": digest(BASE / "data/adapt/public_y7_base.npz"),
            "control": digest(baseline),
            "model": meta["sha256"],
        },
        "conditions": rep,
    }
    save(study.REPORT / "policy_sensitivity.json", result)


if __name__ == "__main__":
    main()
