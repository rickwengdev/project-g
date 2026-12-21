"""Paired image or scene resampling. Each replicate reselects the FPPI cut."""

from __future__ import annotations

from collections.abc import Mapping

import numpy as np

from .matching import ratios, thresholds

FAMILY = ("all", "short_lt16", "fit640_short_lt16", "near", "crowd_ge5", "small_crowd")
MIN_GROUPS = 20
MIN_CHANGES = 5
MIN_DRAWS = 200


def codes(keys, scene_ids):
    if scene_ids is None:
        return np.arange(len(keys))
    if isinstance(scene_ids, Mapping):
        if set(scene_ids) != set(keys):
            raise ValueError("Scene IDs and ground truth differ")
        ids = [scene_ids[k] for k in keys]
    else:
        ids = list(scene_ids)
    if len(ids) != len(keys):
        raise ValueError("Scene IDs must follow sorted image IDs")
    seen = {}
    out = []
    for k in ids:
        if k is None or (isinstance(k, (float, np.floating)) and not np.isfinite(k)):
            raise ValueError("Missing group identifier")
        out.append(seen.setdefault(k, len(seen)))
    return np.asarray(out, dtype=np.int64)


def samples(blocks, draws, seed, batch):
    """Cluster resampling with replacement. Every image in a cluster moves together."""
    rng = np.random.default_rng(seed)
    count = int(blocks.max() + 1)
    for start in range(0, draws, batch):
        n = min(draws - start, batch)
        indexes = rng.integers(0, count, size=(n, count), dtype=np.int64)
        indexes += np.arange(n)[:, None] * count
        weight = np.bincount(indexes.ravel(), minlength=n * count).reshape(n, count)
        yield slice(start, start + n), weight[:, blocks]


def interval(x):
    y = x[np.isfinite(x)]
    return np.quantile(y, [0.025, 0.975]).tolist() if len(y) else None


def empty_info(truth, m):
    empty = truth.empty[m.fp_image]
    score = m.fp_score[empty]
    image = m.fp_image[empty]
    maximum = np.full(len(truth.keys), -np.inf)
    np.maximum.at(maximum, image, score)
    a, b = truth.near_pairs.T
    return score, image, maximum, np.minimum(m.score[a], m.score[b]), m


def auxiliary(truth, info, weight, cut):
    score, image, maximum, pair_score, m = info
    empty_trials = weight[:, truth.empty].sum(1)
    limit = np.searchsorted(-score, -cut, side="left")
    accepted = np.zeros(len(cut))
    end = int(limit.max())
    # Never construct an unbounded [draws, all background detections] array.
    step = max(128, 500000 // len(weight))
    for j in range(0, end, step):
        selection = image[j : min(j + step, end)]
        accepted += (
            weight[:, selection] * (score[j : j + len(selection)][None] > cut[:, None])
        ).sum(1)
    empty_any = (weight * (maximum[None] > cut[:, None])).sum(1)
    pair_weight = weight[:, truth.face_image[truth.near_pairs[:, 0]]]
    pairs = (pair_weight * (pair_score[None] > cut[:, None])).sum(1)
    nms_rate = np.full(len(cut), np.nan)
    if m.suppressed is not None:
        close = truth.masks["near"]
        face_weight = weight[:, truth.face_image[close]]
        event = (m.suppressed[close][None] > cut[:, None]) & (
            m.score[close][None] <= cut[:, None]
        )
        nms_rate = 100 * ratios((face_weight * event).sum(1), face_weight.sum(1))
    return np.column_stack(
        [
            ratios(accepted, empty_trials),
            100 * ratios(empty_any, empty_trials),
            100 * ratios(pairs, pair_weight.sum(1)),
            nms_rate,
        ]
    )


def curves(truth, matches, contrasts, blocks, budgets, draws, seed):
    names = list(truth.masks)
    shape = (draws, len(names))
    paths = {}
    for c in contrasts:
        for b in budgets:
            paths[c, b] = {
                k: np.empty(shape, "d")
                for k in ("delta", "rescued", "lost", "net", "fraction_missed")
            }
            paths[c, b]["aux"] = np.empty((draws, 4), "d")
    if not draws:
        return paths
    info = {m: empty_info(truth, v) for m, v in matches.items()}
    workload = max(1, len(truth.keys), len(truth.face_image), len(truth.near_pairs))
    batch = max(1, min(96, 1200000 // workload))
    for sl, w in samples(blocks, draws, seed, batch):
        face_weight = w[:, truth.face_image]
        denominator = truth.scores(face_weight)
        cut = {k: thresholds(match, w, budgets) for k, match in matches.items()}
        for j, b in enumerate(budgets):
            hits = {
                m: match.score[None] > cut[m][:, j, None]
                for m, match in matches.items()
            }
            aux = {m: auxiliary(truth, info[m], w, cut[m][:, j]) for m in matches}
            missed = {}
            for name, (ref, alt) in contrasts.items():
                h0, h1 = hits[ref], hits[alt]
                rescued = truth.scores(face_weight * (h1 & ~h0))
                lost = truth.scores(face_weight * (h0 & ~h1))
                if ref not in missed:
                    missed[ref] = truth.scores(face_weight * ~h0)
                d = paths[name, b]
                d["net"][sl] = rescued - lost
                d["delta"][sl] = 100 * ratios(rescued - lost, denominator)
                d["rescued"][sl] = 100 * ratios(rescued, denominator)
                d["lost"][sl] = 100 * ratios(lost, denominator)
                d["fraction_missed"][sl] = ratios(rescued, missed[ref])
                d["aux"][sl] = aux[alt] - aux[ref]
    return paths


def attach(results, paths, bin_names, draws):
    """Pointwise intervals plus a one-sided simultaneous lower bound for focal bins.

    The max statistic is centered and scaled by each contrast's bootstrap SD.
    Results are within this one exploratory call only. No publication decision
    is based on a sparsely supported or zero-variance sample.
    """
    focus = []
    for (name, b), path in paths.items():
        entry = results[name][f"{b:g}"]
        for i, bin_name in enumerate(bin_names):
            row = entry[bin_name]
            x = path["delta"][:, i]
            row.update(
                ci95_pp=interval(x),
                valid_draws=int(np.isfinite(x).sum()),
                rescued_ci95_pp=interval(path["rescued"][:, i]),
                lost_ci95_pp=interval(path["lost"][:, i]),
                net_tp_ci95=interval(path["net"][:, i]),
                recovered_fraction_ci95=interval(path["fraction_missed"][:, i]),
                recovered_fraction_valid_draws=int(
                    np.isfinite(path["fraction_missed"][:, i]).sum()
                ),
            )
            row["simultaneous_lower95_pp"] = None
            row["max_t_p_one_sided"] = None
            row["positive_simultaneous"] = None
            if bin_name not in FAMILY:
                continue
            if (
                draws < MIN_DRAWS
                or row["n_scenes"] < MIN_GROUPS
                or not np.isfinite(x).all()
            ):
                row["simultaneous_status"] = "insufficient_support"
                continue
            sd = float(x.std(ddof=1))
            if sd <= 1e-10:
                row["simultaneous_status"] = "degenerate"
                continue
            # Include sparse observed changes in multiplicity control. They remain
            # ineligible for a positive claim, even with a high bootstrap bound.
            focus.append((row, x, sd))
        for i, k in enumerate(
            (
                "delta_empty_fppi",
                "delta_empty_any_pp",
                "delta_both_neighbors_pp",
                "delta_near_nms_compatible_pp",
            )
        ):
            entry["auxiliary"][k + "_ci95"] = interval(path["aux"][:, i])
            entry["auxiliary"][k + "_valid_draws"] = int(
                np.isfinite(path["aux"][:, i]).sum()
            )
    if focus:
        tmax = np.maximum.reduce([(x - row["delta_pp"]) / sd for row, x, sd in focus])
        q = max(float(np.quantile(tmax, 0.95, method="higher")), 0.0)
        for row, x, sd in focus:
            lower = max(-100.0, row["delta_pp"] - q * sd)
            row["simultaneous_lower95_pp"] = lower
            row["max_t_p_one_sided"] = float(
                (1 + np.sum(tmax >= row["delta_pp"] / sd)) / (1 + draws)
            )
            row["simultaneous_status"] = (
                "sparse_change" if row["changed_scenes"] < MIN_CHANGES else "estimated"
            )
            if row["changed_scenes"] >= MIN_CHANGES:
                row["positive_simultaneous"] = bool(
                    lower > 0 and row["max_t_p_one_sided"] < 0.05
                )
    return {
        "scope": "All eligible focal bins, operating budgets and method contrasts in this call only",
        "focal_bins": [n for n in FAMILY if n in bin_names],
        "family_size": len(focus),
        "min_scene_support": MIN_GROUPS,
        "min_changed_scenes": MIN_CHANGES,
        "min_draws": MIN_DRAWS,
        "interval": "paired scene/image percentile 95%, pointwise",
        "simultaneous": "one-sided bootstrap max-T using marginal SD, exploratory",
    }
