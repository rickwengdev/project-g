"""Development mechanism ablation and exact NMS failure audit on WIDER Hard."""

from __future__ import annotations

import json
from collections import Counter
from time import perf_counter

import numpy as np

from experiments.frontier.wider_ap import annotations
from experiments.selective.common import digest, save
from experiments.selective.explore import compare, pool, warm

from . import bootstrap as boot
from .assess import evaluate
from .matching import Matches, Truth, ious, thresholds
from .wider import BANKS, TARGET, rss

BUDGETS = (0.01, 0.1, 1.0)
ARMS = ("nms", "vote", "dynamic")
CONTROLS = ("location", "dynamic_seed", "geometry", "ranking")


def unrolled():
    wh = warm.shapes()
    source = {k: warm.read(k) for k in warm.VIEWS["quartet"]}
    bank = {a: compare.read(BANKS["quartet_" + a]) for a in ARMS}
    bank.update({k: {} for k in CONTROLS})
    raw = {}
    verified = Counter()
    for i, (k, shape) in enumerate(wh.items()):
        rows = warm.bank(source, warm.VIEWS["quartet"], k, shape)
        raw[k] = rows[:, :5].copy()
        for mode in ("nms", "vote", "dynamic"):
            if not np.array_equal(pool.predict(rows, *shape, mode), bank[mode][k]):
                raise ValueError("Public-development replay failed for " + mode)
            verified[mode] += 1
        for mode in ("location", "geometry", "ranking"):
            bank[mode][k] = pool.predict(rows, *shape, mode)
        bank["dynamic_seed"][k] = pool.dynamic(
            rows, *shape, geometry=False, ranking=False
        )
        if i % 500 == 0:
            print("Replayed", i, "peak MiB", round(rss(), 1), flush=True)
    return wh, bank, raw, dict(verified)


def _near_checks(truth, nms, raw, cutoff):
    """Higher scored survivors with continuous IoU >0.4 in the source NMS.

    Only count an adverse deletion when the corresponding raw proposal was
    above the global NMS operating cutoff and matched this exact missing GT.
    """
    n = len(truth.face_image)
    values = {
        key: np.zeros(n, bool)
        for key in (
            "raw_candidate_above_cut",
            "removed_overlap_higher_survivor",
            "removed_neighbor_true_positive",
            "all_blockers_neighbor_true_positive",
        )
    }
    truncation = 0
    for k, (b, v, near, sl) in zip(truth.keys, truth.entries, strict=True):
        if not v.any():
            continue
        p = nms[k].astype("d")
        q = raw[k].astype("d")
        if len(p) == 750 and p[-1, 4] > cutoff:
            truncation += 1
        p = p[p[:, 4] > cutoff]
        q = q[q[:, 4] > cutoff]
        if not len(q):
            continue
        indices = np.cumsum(v) - 1
        overlaps = ious(q, b, True)
        top = overlaps.argmax(1)
        rows = np.flatnonzero(v[top] & (overlaps.max(1) >= 0.5))
        if not len(rows):
            continue
        positions = indices[top[rows]]
        values["raw_candidate_above_cut"][sl.start + positions] = True
        if not len(p):
            continue
        ov = ious(p, b, True)
        hit = ov.argmax(1)
        matched = np.full(len(p), -1, dtype=int)
        seen = set()
        for j, a in enumerate(hit):
            if ov[j, a] >= 0.5 and v[a] and a not in seen:
                matched[j] = indices[a]
                seen.add(a)
        survivors = set(map(tuple, p))
        for r, t in zip(rows, positions, strict=True):
            if tuple(q[r]) in survivors:
                continue
            keep = np.flatnonzero(
                (p[:, 4] > q[r, 4])
                & (ious(q[r : r + 1], p, False)[0].astype("f") > np.float32(0.4))
            )
            if not len(keep):
                continue
            j = sl.start + t
            values["removed_overlap_higher_survivor"][j] = True
            opposite = np.array([matched[h] >= 0 and near[t, matched[h]] for h in keep])
            if opposite.any():
                values["removed_neighbor_true_positive"][j] = True
            if opposite.all():
                values["all_blockers_neighbor_true_positive"][j] = True
    return values, truncation


def suppress(t, bank, raw, points):
    cutoff = points["methods"]["nms"]["0.1"]["exclude_score_le"]
    cases, trunc = _near_checks(t, bank["nms"], raw, cutoff)
    nms = Matches.create(t, bank["nms"])
    dead = nms.score <= cutoff
    victims = {"nms_misses": dead, "nms_near_misses": dead & t.masks["near"]}
    for a in ("vote", "dynamic"):
        alt = Matches.create(t, bank[a])
        victims["rescued_by_" + a] = dead & (
            alt.score > points["methods"][a]["0.1"]["exclude_score_le"]
        )
    return {
        "truncated_at_750_above_cut": trunc,
        "denominators": {k: int(m.sum()) for k, m in victims.items()},
        "diagnostics": {
            name: {c: int((v & mask).sum()) for c, v in cases.items()}
            for name, mask in victims.items()
        },
    }


def loo(t, bank, domains):
    ids = boot.codes(t.keys, domains)
    n = ids.max() + 1
    leave = (np.arange(n)[:, None] != ids[None, :]).astype("i8")
    fw = leave[:, t.face_image]
    denominator = fw.sum(1)
    out = {}
    for name in ("vote", "dynamic"):
        m = Matches.create(t, bank[name])
        limit = thresholds(m, leave, BUDGETS)
        res = []
        for j in range(len(BUDGETS)):
            res.append(
                100 * ((m.score[None] > limit[:, j, None]) * fw).sum(1) / denominator
            )
        out[name] = np.array(res)
    diff = out["dynamic"] - out["vote"]
    return {
        f"{b:g}": {
            "min_delta_pp": float(d.min()),
            "max_delta_pp": float(d.max()),
            "positive_events_left_out": int((d > 0).sum()),
            "n": len(d),
        }
        for b, d in zip(BUDGETS, diff, strict=True)
    }


def run():
    start = perf_counter()
    wh, bank, raw, check = unrolled()
    gt = {k: (b, v[:, 2]) for k, (b, v) in annotations().items()}
    domains = {k: k.split("/")[0] for k in gt}
    points = evaluate(
        bank,
        gt,
        baseline="nms",
        image_wh=wh,
        scene_ids=domains,
        draws=0,
        fppi=BUDGETS,
        wider_protocol=True,
        contrasts={
            "vote_rank": ("location", "vote"),
            "dynamic_rank": ("geometry", "dynamic"),
            "dynamic_geometry": ("ranking", "dynamic"),
            "seed_vs_nms": ("nms", "dynamic_seed"),
            "dynamic_geometry_unboosted": ("dynamic_seed", "geometry"),
            "dynamic_rank_unadjusted": ("dynamic_seed", "ranking"),
        },
    )
    t = Truth.create(gt, wh, wider_protocol=True)
    report = {
        "scope": "Exploratory public WIDER validation. Controlled point estimates, no additional significance testing.",
        "replay_exact_images": check,
        "hard_nms_support": suppress(t, bank, raw, points),
        "leave_one_event_out_dynamic_minus_vote": loo(t, bank, domains),
        "points": {
            m: {
                b: {
                    k: r[k]
                    for k in ("tp", "fp", "recall", "exclude_score_le", "fp_types")
                }
                for b, r in values.items()
            }
            for m, values in points["methods"].items()
        },
        "paired": {
            m: {
                b: {
                    k: {x: r[k][x] for x in ("rescued", "lost", "net_tp", "delta_pp")}
                    for k in ("all", "short_lt16", "near", "small_crowd")
                }
                for b, r in values.items()
            }
            for m, values in points["paired"].items()
        },
        "sha256": {k: digest(p) for k, p in BANKS.items()},
        "resources": {"seconds": perf_counter() - start, "peak_mib": rss()},
    }
    save(TARGET / "mechanism.json", report)
    print(
        json.dumps(
            {
                m: [v[f"{b:g}"]["tp"] for b in BUDGETS]
                for m, v in report["points"].items()
            }
        ),
        flush=True,
    )
    print(report["resources"], flush=True)


if __name__ == "__main__":
    run()
