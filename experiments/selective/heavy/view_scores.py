"""Paired descriptive estimators for the registered training-development views."""

from __future__ import annotations

import argparse
import json
from itertools import pairwise
from pathlib import Path

import numpy as np

from experiments.l4.common import finish
from experiments.selective.common import digest, save
from experiments.selective.public import pg_metrics

from . import views

GROUPS = ("all_valid", "height_lt20", "height_lt10")


def load(key, mode, keys, gt, suite=views):
    variants = ("landscape", "portrait") if mode == "rect1280" else (mode,)
    if not all(suite.verified(key, v) for v in variants):
        return None
    rows = {}
    best = {}
    costs = {}
    independent = {}
    information = []
    for view in variants:
        p = suite.item(key, view)
        info = json.loads(p.with_suffix(".ok").read_text())
        if info["key"] != key or info["view"] != view:
            raise ValueError("Wrong cache")
        information.append(info)
        with np.load(p, allow_pickle=False) as f:
            ids = f["idx"]
            a = np.split(f["raw"], f["counts"][:-1].cumsum()) if len(ids) else []
            c = np.split(f["best"], f["targets"][:-1].cumsum()) if len(ids) else []
            ratios = f["scales"]
        for i, x, y in zip(ids, a, c, strict=True):
            if (
                i in rows
                or y.shape != (len(gt[keys[i]][0]),)
                or x.shape[1] != 6
                or np.any(x[:, 4] <= 0.05)
            ):
                raise ValueError("Broken per-view record")
            rows[i] = x
            best[i] = y
        if len(ids):
            if info["calls"] % len(ids):
                raise ValueError("Inconsistent view count")
            for i, ratio in zip(ids, ratios, strict=True):
                costs[i] = info["calls"] // len(ids) * info["input"]["mac"]
                independent[i] = float(ratio)
    if set(rows) != set(range(len(keys))):
        raise ValueError("Incomplete selected images")
    return {
        "raw": [rows[i] for i in range(len(keys))],
        "best": [best[i] for i in range(len(keys))],
        "mac": np.asarray([costs[i] for i in range(len(keys))], "d"),
        "scale_median": float(np.median(list(independent.values()))),
        "parts": information,
    }


def score(views_for_arm, gt, weights, denom):
    raw = []
    best = []
    for proposals, seen in zip(
        zip(*(v["raw"] for v in views_for_arm), strict=True),
        zip(*(v["best"] for v in views_for_arm), strict=True),
        strict=True,
    ):
        raw.append(np.concatenate(proposals))
        best.append(np.maximum.reduce(seen))
    cost = np.stack([v["mac"] for v in views_for_arm]).sum(0)
    pred = [finish(a)[:, :5] for a in raw]
    inc005 = []
    inc05 = []
    capped = []
    nms = []
    post = []
    at_half = []
    fp_half = []
    found75 = []
    flags = []
    for proposals, a, ceiling, (boxes, mask) in zip(
        raw, pred, best, gt.values(), strict=True
    ):
        marks = pg_metrics.marks(a, (boxes, mask))
        flags.append(marks)
        kept = pg_metrics.matrix(marks[:, 0])
        higher = pg_metrics.matrix(marks[:, 1])
        inc005.append((mask & (ceiling[:, None] > 0.005)).sum(0))
        inc05.append((mask & (ceiling[:, None] > 0.05)).sum(0))
        if len(proposals) > 5000:
            top = proposals[np.argsort(-proposals[:, 4], kind="stable")[:5000]]
            capped.append((mask & (views.coverage(top, boxes)[:, None] > 0.05)).sum(0))
        else:
            capped.append(inc05[-1])
        nms.append((mask & (views.coverage(a, boxes)[:, None] > 0.05)).sum(0))
        post.append(kept[:, 3:].sum(0))
        found75.append(higher[:, 3:].sum(0))
        display = kept[a[:, 4] >= 0.5]
        at_half.append(display[:, 3:].sum(0))
        fp_half.append(display[:, :3].sum(0) - display[:, 3:].sum(0))
    data = np.concatenate(pred)
    markers = np.concatenate(flags)
    metrics = {}
    for j, cut in enumerate((50, 75)):
        ix = pg_metrics.bins(data[:, 4])
        matrix = pg_metrics.matrix(markers[:, j])
        hist = np.column_stack(
            [np.bincount(ix, weights=b, minlength=1000) for b in matrix.T]
        )
        metrics["ap" + str(cut)] = pg_metrics.integrate(hist, denom[0])
    counts = {
        name: np.asarray(v, "d")
        for name, v in {
            "coverage005": inc005,
            "coverage05": inc05,
            "after_top5000": capped,
            "after_nms": nms,
            "recall05": post,
            "recall50": at_half,
            "fp50": fp_half,
            "recall_at_iou75": found75,
        }.items()
    }
    cascade = [
        "coverage005",
        "coverage05",
        "after_top5000",
        "after_nms",
        "recall05",
        "recall50",
    ]
    if any(
        np.any(counts[next_stage] > counts[stage])
        for stage, next_stage in pairwise(cascade)
    ):
        raise ValueError("Impossible support ordering")
    draws = {
        k: np.divide(
            weights @ v, denom, out=np.full_like(denom, np.nan), where=denom > 0
        )
        for k, v in counts.items()
        if k != "fp50"
    }
    ap_samples = {
        "n": np.array(list(map(len, pred))),
        "scores": data[:, 4],
        "flags": markers,
    }
    return {
        "gmac_per_image": float(cost.mean() / 1e9),
        "gflop_per_image": float(cost.mean() * 2 / 1e9),
        "pre_nms": sum(map(len, raw)),
        "post_nms": len(data),
        "frames_over_pre_cap": sum(len(a) > 5000 for a in raw),
        "frames_at_post_cap": sum(len(a) == 750 for a in pred),
        "counts": counts,
        "draws": draws,
        "metrics": metrics,
        "ap_samples": ap_samples,
    }


def _interval(values):
    finite = values[1:][np.isfinite(values[1:])]
    return {
        "pp": float(values[0]),
        "ci95_pp": np.quantile(finite, [0.025, 0.975]).tolist(),
        "valid_resamples": len(finite),
    }


def summarize(key, *, partial=False, bootstrap_ap=False, suite=views):
    cfg = suite.plan()
    keys = suite.sample()
    gt = suite.truth(keys)
    mass = np.stack([mask.sum(0) for boxes, mask in gt.values()]).astype("d")
    rng = np.random.default_rng(views.SEED)
    weights = np.vstack(
        (
            np.ones(len(keys)),
            rng.multinomial(
                len(keys), np.ones(len(keys)) / len(keys), cfg["bootstrap_images"]
            ),
        )
    )
    denom = weights @ mass
    active = {}
    for view in sorted({v for vv in views.CONTROL.values() for v in vv}):
        obj = load(key, view, keys, gt, suite)
        if obj is not None:
            active[view] = obj
    comparing = {}
    for arm, parts in views.CONTROL.items():
        if all(p in active for p in parts):
            comparing[arm] = score([active[p] for p in parts], gt, weights, denom)
    if "s640" not in comparing or (
        not partial and set(comparing) != set(views.CONTROL)
    ):
        raise ValueError("Registered views are incomplete")
    meta = {
        "key": key,
        "plan": digest(suite.PLAN),
        "control_sha256": digest(Path(__file__)),
        "scope": "Original weights on old WIDER train-dev. Overlap with pretraining is likely. Descriptive only, no official difficulty AP.",
        "paired_images": len(keys),
        "unit": "One additional convolution MAC = two nominal FLOPs. Includes transposed convolution. No wall-clock speed claim.",
        "targets": dict(zip(GROUPS, map(int, mass.sum(0)), strict=True)),
        "positive_frames": dict(zip(GROUPS, map(int, (mass > 0).sum(0)), strict=True)),
        "largest_image_fraction": dict(
            zip(GROUPS, (mass.max(0) / mass.sum(0)).tolist(), strict=True)
        ),
        "missing": sorted(set(views.CONTROL) - set(comparing)),
        "arms": {},
        "sources": {
            n: {"median_scale": v["scale_median"], "observations": v["parts"]}
            for n, v in active.items()
        },
    }
    base = comparing["s640"]
    if bootstrap_ap:
        # Compute AP numerators via the nonempty all-valid denominator. A
        # resample with zero tiny faces is undefined, not a zero-AP observation.
        all_valid = np.repeat(mass[:, :1], 3, axis=1)
        sampler = pg_metrics.Sampler(
            keys, all_valid, "image", cfg["bootstrap_images"], views.SEED
        )
        for item in comparing.values():
            v = sampler.sample(item["ap_samples"], 50)
            v = np.divide(
                v * denom[:, :1],
                denom,
                out=np.full_like(denom, np.nan),
                where=denom > 0,
            )
            np.testing.assert_allclose(
                v[0], item["metrics"]["ap50"], rtol=0, atol=1e-10
            )
            item["draws"]["ap50"] = v
    artifact = {"gt_counts": mass, "keys": np.asarray(keys)}
    for arm, item in comparing.items():
        row = {
            k: v
            for k, v in item.items()
            if k not in ("draws", "counts", "metrics", "ap_samples")
        }
        row["views"] = views.CONTROL[arm]
        for name, data in item["counts"].items():
            artifact[arm + "_" + name] = data
        for j, g in enumerate(GROUPS):
            scorecard = {name: float(x[j]) for name, x in item["metrics"].items()}
            for name, x in item["draws"].items():
                scorecard[name] = float(x[0, j])
            scorecard["hits"] = {
                n: int(x[:, j].sum()) for n, x in item["counts"].items()
            }
            hits = scorecard["hits"]
            scorecard["losses"] = {
                "missing_at_005": int(mass[:, j].sum()) - hits["coverage005"],
                "score_005_to_05": hits["coverage005"] - hits["coverage05"],
                "top_5000": hits["coverage05"] - hits["after_top5000"],
                "nms_and_cap": hits["after_top5000"] - hits["after_nms"],
                "one_to_one": hits["after_nms"] - hits["recall05"],
                "display_05_to_50": hits["recall05"] - hits["recall50"],
            }
            pos = mass[:, j] > 0
            count = item["counts"]["recall05"][:, j]
            change = count - base["counts"]["recall05"][:, j]
            removed = mass[:, j].sum() - mass[:, j]
            good = (removed > 0) & pos
            leave_out = 100 * (change.sum() - change[good]) / removed[good]
            scorecard["recall05_per_positive_frame"] = float(
                (count[pos] / mass[pos, j]).mean()
            )
            scorecard["leave_one_positive_frame_out_delta_pp"] = [
                float(leave_out.min()),
                float(leave_out.max()),
            ]
            scorecard["paired_vs_s640"] = {
                name: _interval(100 * (x[:, j] - base["draws"][name][:, j]))
                for name, x in item["draws"].items()
            }
            cost_extra = item["gflop_per_image"] - base["gflop_per_image"]
            scorecard["recall_pp_per_extra_100_gflop"] = (
                None
                if cost_extra <= 0
                else float(
                    100 * scorecard["paired_vs_s640"]["recall05"]["pp"] / cost_extra
                )
            )
            row[g] = scorecard
        meta["arms"][arm] = row
        print(
            key,
            arm,
            round(row["gflop_per_image"], 1),
            np.round(
                np.array([row[g]["coverage005"] for g in GROUPS]) * 100, 2
            ).tolist(),
            np.round(np.array([row[g]["recall05"] for g in GROUPS]) * 100, 2).tolist(),
            round(row["all_valid"]["ap50"] * 100, 3),
            flush=True,
        )
    suffix = "_partial" if partial else ""
    out = suite.ROOT / (key + suffix + "_counts.npz")
    np.savez_compressed(out, **artifact)
    meta["counts_sha256"] = digest(out)
    save(suite.OUT / (key + suffix + ".json"), meta)
    return meta


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("keys", nargs="+", choices=list(views.SOURCE))
    p.add_argument("--partial", action="store_true")
    p.add_argument("--bootstrap-ap", action="store_true")
    args = p.parse_args()
    for key in args.keys:
        summarize(key, partial=args.partial, bootstrap_ap=args.bootstrap_ap)
