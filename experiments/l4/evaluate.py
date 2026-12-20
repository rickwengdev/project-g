"""Paired transfer statistics. Network families receive equal weight, as do models within each family."""

import json
import sys
from collections import defaultdict
from time import sleep

import numpy as np
from scipy.sparse import csr_matrix

from experiments.direction.metrics import bootstrap
from experiments.direction.verify_results import direct
from experiments.frontier.wider_ap import GRID, flags
from experiments.robust.data import digest

from .build import verify
from .capture import dest, load
from .common import OUT, PLAN, ROOT, finish, save
from .panels import ground_truth
from .registry import ADAPTERS, FILES, LOCK, family, variants

SPLITS = ("ufdd", "oi")


def measure(pred, gt, draw=None, cut=0.5):
    if set(pred) != set(gt):
        raise ValueError("Different image sets")
    h = np.zeros((len(gt), len(GRID), 2), "d")
    den = np.empty(len(gt))
    all_scores = np.concatenate([x[:, 4] for x in pred.values()]).astype("d")
    hi, lo = all_scores.max(), all_scores.min()
    for i, k in enumerate(sorted(gt)):
        p = pred[k]
        boxes, valid = gt[k]
        den[i] = valid.sum()
        if not len(p):
            continue
        if not np.isfinite(p).all() or np.any(np.diff(p[:, 4]) > 0):
            raise ValueError(k)
        if len(boxes):
            include, tp = flags(p, boxes, valid[:, None], min_iou=cut)
        else:
            include = np.ones((len(p), 1), bool)
            tp = np.zeros_like(include)
        score = (p[:, 4].astype("d") - lo) / (hi - lo) if hi > lo else np.ones(len(p))
        bins = np.searchsorted(-GRID, -score, side="left")
        np.add.at(h[i], bins, np.column_stack([include, tp]))
    if draw is None:
        draw = np.ones((1, len(gt)))
    sparse = csr_matrix(h.reshape(len(gt), -1))
    rows = []
    for start in range(0, len(draw), 128):
        w = draw[start : start + 128]
        cur = (sparse.T @ w.T).T.reshape(len(w), len(GRID), 2)
        keep, hit = cur.cumsum(1).transpose(2, 0, 1)
        envelope = np.maximum.accumulate((hit / keep.clip(1.0))[:, ::-1], axis=1)[
            :, ::-1
        ]
        rows.append((cur[:, :, 1] * envelope).sum(1) / (w @ den))
    return np.concatenate(rows)


def diff(a):
    return {
        "pp": float(a[0]),
        "ci95": np.quantile(a[1:], [0.025, 0.975]).tolist(),
        "lower_one_sided_two_domains": float(np.quantile(a[1:], 0.05 / 2)),
    }


def score(k, s, gt, entry):
    cache, direct_prediction, n = load(k, s)
    ops = variants(entry["few16"])
    a = ADAPTERS[k]
    arm = {}
    rows = {}
    draws = bootstrap(len(gt))
    for label, t in ops.items():
        proposals = {name: a.replay(k, x, t) for name, x in cache.items()}
        p = {name: finish(x)[:, :5] for name, x in proposals.items()}
        count = sum(map(len, proposals.values()))
        if label == "zero":
            counter = direct(p, gt)["ap50"]
            p = direct_prediction
            count = n
        counts = direct(p, gt)
        ap = measure(
            p, gt, draws if label in ("base", "zero", "geometry", "few16") else None
        )
        np.testing.assert_allclose(ap[0], counts["ap50"], rtol=0, atol=1.0e-9)
        counts.update(
            ap75=float(measure(p, gt, cut=0.75)[0]),
            proposals=count,
            kept=sum(map(len, p.values())),
        )
        if label == "zero":
            counts["replay_ap50"] = counter
            counts["replay_gap_pp"] = (float(ap[0]) - counter) * 100
        if len(ap) > 1:
            rows[label] = ap
            counts["vs_base"] = diff((ap - rows["base"]) * 100)
        counts["delta_pp"] = float((ap[0] - rows["base"][0]) * 100)
        arm[label] = counts
    print(
        k,
        s,
        "base,zero,few,delta",
        *(round(100 * arm[name]["ap50"], 3) for name in ("base", "zero", "few16")),
        round(arm["zero"]["delta_pp"], 3),
        flush=True,
    )
    return arm, rows


def summarize(s, items, arrays):
    grouped = defaultdict(list)
    for k in items:
        grouped[family(k)].append(k)
    unseen = sorted(set(grouped) - {"YOLOv5"})

    def mean(group, arm):
        return np.mean(
            [(arrays[k][arm] - arrays[k]["base"]) * 100 for k in grouped[group]], axis=0
        )

    by_family = {}
    for g in grouped:
        by_family[g] = {
            a: diff(mean(g, a))
            if a in arrays[grouped[g][0]]
            else {"pp": float(np.mean([items[k][a]["delta_pp"] for k in grouped[g]]))}
            for a in PLAN["arms"]
        }
    macro = {}
    for a in PLAN["arms"]:
        if a in ("zero", "geometry", "few16"):
            macro[a] = diff(np.mean([mean(g, a) for g in unseen], axis=0))
        else:
            macro[a] = {"pp": float(np.mean([by_family[g][a]["pp"] for g in unseen]))}
    return {
        "split": s,
        "unseen": unseen,
        "family": by_family,
        "macro": macro,
        "models": items,
    }


def run(wait):
    state = verify()
    gt = {s: ground_truth(s) for s in SPLITS}
    all_results = {s: {} for s in SPLITS}
    all_samples = {s: {} for s in SPLITS}
    pending = {(k, s) for k in FILES for s in SPLITS}
    while pending:
        ready = [
            (k, s) for k, s in sorted(pending) if dest(k, s).with_suffix(".ok").exists()
        ]
        if not ready:
            if not wait:
                raise FileNotFoundError(sorted(pending))
            sleep(4)
            continue
        for k, s in ready:
            path = ROOT / "scores" / f"{k}_{s}.npz"
            path.parent.mkdir(exist_ok=True)
            if path.exists():
                with np.load(path) as f:
                    if str(f["fingerprint"]) != digest(LOCK) + digest(dest(k, s)):
                        raise ValueError("Changed score source")
                    all_results[s][k] = json.loads(str(f["summary"]))
                    all_samples[s][k] = {
                        m: f[m] for m in ("base", "geometry", "zero", "few16")
                    }
            else:
                obj, samples = score(k, s, gt[s], state["models"][k])
                np.savez(
                    path,
                    fingerprint=digest(LOCK) + digest(dest(k, s)),
                    summary=json.dumps(obj, allow_nan=False),
                    **samples,
                )
                all_results[s][k] = obj
                all_samples[s][k] = samples
            pending.remove((k, s))
    panels = {
        s: summarize(s, {k: all_results[s][k] for k in sorted(FILES)}, all_samples[s])
        for s in SPLITS
    }
    unseen = panels["ufdd"]["unseen"]
    wins = [
        g
        for g in unseen
        if all(panels[s]["family"][g]["zero"]["pp"] > 0 for s in SPLITS)
    ]
    ok = (
        all(
            p["macro"]["zero"]["lower_one_sided_two_domains"] > 0
            for p in panels.values()
        )
        and len(wins) > len(unseen) / 2
    )
    save(
        OUT / "blind.json",
        {"lock_sha256": digest(LOCK), "panels": panels, "positive_on_both": wins, "passed": ok},
    )
    print("primary", ok, wins)


if __name__ == "__main__":
    run("--wait" in sys.argv)
