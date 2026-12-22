"""What the few-label box calibration is made of.

Descriptive analysis of saved detections on the two external face cohorts that
earlier studies already opened. Nothing here is a new test. No image is read.
Boxes are x, y, width, height with the origin at the top left.
"""

import json
from itertools import combinations
from pathlib import Path

import numpy as np
from scipy.io import loadmat

from experiments.selective.explore import compare
from experiments.selective.finalset import assets, panels
from experiments.selective.models import family

ROOT = Path(__file__).resolve().parents[2]
BANK = ROOT / "data/universal_delta/face/outside"
RULES = ROOT / "reports/universal_delta/face/outside/fewshot.json"
OUT = ROOT / "reports/box_convention"
OLD = {"afw": "anno2.mat", "pascal": "Annotations_Face_PASCALLayout_large.mat"}
SCORE, OVERLAP, QUORUM = 0.4, 0.45, 20


def overlap(p, q):
    """IoU of every row of p with every row of q."""
    low = np.maximum(p[:, None, :2], q[None, :, :2])
    high = np.minimum((p[:, :2] + p[:, 2:4])[:, None], q[:, :2] + q[:, 2:4])
    inter = (high - low).clip(0).prod(2)
    return inter / (p[:, 2:4].prod(1)[:, None] + q[:, 2:4].prod(1) - inter).clip(1e-9)


def mutual(p, q):
    """Pairs that are each other's best match at IoU >= OVERLAP."""
    if not len(p) or not len(q):
        return np.empty(0, int), np.empty(0, int)
    iou = overlap(p, q)
    j = iou.argmax(1)
    keep = np.flatnonzero((iou.max(1) >= OVERLAP) & (iou.argmax(0)[j] == np.arange(len(j))))
    return keep, j[keep]


def offsets(p, t):
    """Centre shift in units of the first box, then log width and height ratios."""
    shift = (t[:, :2] + 0.5 * t[:, 2:4] - p[:, :2] - 0.5 * p[:, 2:4]) / p[:, 2:4]
    return np.column_stack([shift, np.log(t[:, 2:4] / p[:, 2:4])])


def move(p, d):
    """Apply one four-number rule to boxes; extra columns are kept."""
    q = np.array(p, "d")
    size = q[:, 2:4] * np.exp(d[2:])
    q[:, :2] += d[:2] * q[:, 2:4] + 0.5 * (q[:, 2:4] - size)
    q[:, 2:4] = size
    return q


def rule_iou(d):
    """IoU between a box and the same box after the rule: how far apart two conventions are."""
    unit = np.array([[0.0, 0.0, 1.0, 1.0]])
    return float(overlap(unit, move(unit, np.asarray(d, "d")))[0, 0])


def rules(budget=64):
    doc = json.loads(RULES.read_text())["domains"]
    return {
        s: {k: np.array(v[f"direct{budget}"]["delta"]) for k, v in doc[s]["models"].items()}
        for s in panels.SPLITS
    }


def detections(stage, key, split):
    return compare.read(BANK / stage / f"{key}_{split}_base.npz")


def vectors():
    """Part 1: is the rule a property of the dataset, or of the detector?"""
    out = {}
    for budget in (16, 64):
        table = rules(budget)
        for s, by_model in table.items():
            keys = sorted(by_model)
            d = np.stack([by_model[k] for k in keys])
            groups = sorted({family(k) for k in keys})
            fam = np.stack([d[[family(k) == g for k in keys]].mean(0) for g in groups])
            out.setdefault(s, {})[str(budget)] = {
                "models": len(keys),
                "families": len(groups),
                "median": np.median(d, 0).round(4).tolist(),
                "sd_over_models": d.std(0, ddof=1).round(4).tolist(),
                "sd_over_families": fam.std(0, ddof=1).round(4).tolist(),
                "rule_iou_of_median": round(rule_iou(np.median(d, 0)), 3),
                "rule_iou_range_over_models": [round(v, 3) for v in (min(map(rule_iou, d)), max(map(rule_iou, d)))],
            }
    med = {s: np.array(out[s]["64"]["median"]) for s in out}
    out["between_sources_sd"] = np.stack(list(med.values())).std(0, ddof=1).round(4).tolist()
    return out


def pairs(stage, split, table):
    """Matched detections after each model's own rule. One row per model and labelled face."""
    reader = getattr(panels, stage)
    truth = reader.ground_truth(split)
    names = sorted(truth)
    start = np.cumsum([0] + [int(truth[n][1].sum()) for n in names])
    keys = sorted(table[split])
    faces = np.concatenate([truth[n][0][truth[n][1]] for n in names])
    boxes = np.full((len(keys), len(faces), 4), np.nan)
    raw = np.full((len(keys), len(faces), 4), np.nan)
    for a, k in enumerate(keys):
        found = detections(stage, k, split)
        for n, first in zip(names, start):
            b, valid = truth[n]
            p = found[n].astype("d")
            p = p[(p[:, 4] >= SCORE) & (p[:, 2:4] >= 1).all(1)]
            q = move(p, table[split][k])
            i, j = mutual(q[:, :4], b[valid])
            boxes[a, first + j] = q[i, :4]
            raw[a, first + j] = p[i, :4]
    return keys, faces, boxes, raw


def diagonal(p, q):
    ok = np.isfinite(p[:, 0]) & np.isfinite(q[:, 0])
    out = np.full(len(p), np.nan)
    if ok.any():
        low = np.maximum(p[ok, :2], q[ok, :2])
        high = np.minimum(p[ok, :2] + p[ok, 2:4], q[ok, :2] + q[ok, 2:4])
        inter = (high - low).clip(0).prod(1)
        out[ok] = inter / (p[ok, 2:4].prod(1) + q[ok, 2:4].prod(1) - inter)
    return out


def anatomy(stage, split, table, rng):
    """Part 2: what is left after the rule, and whose disagreement is it?"""
    keys, faces, boxes, raw = pairs(stage, split, table)
    n_models, n_faces = boxes.shape[:2]
    hit = np.isfinite(boxes[:, :, 0])
    after = np.stack([diagonal(boxes[a], faces) for a in range(n_models)])
    before = np.stack([diagonal(raw[a], faces) for a in range(n_models)])

    def share(x, level):
        return round(float(np.nanmean(np.where(hit, x >= level, np.nan))) * 100, 2)

    out = {
        "labelled_faces": int(n_faces),
        "matched_share_per_model": round(float(hit.mean()) * 100, 2),
        "median_iou_before": round(float(np.nanmedian(before)), 3),
        "median_iou_after": round(float(np.nanmedian(after)), 3),
        "pairs_at_or_above_0.50": [share(before, 0.5), share(after, 0.5)],
        "pairs_at_or_above_0.75": [share(before, 0.75), share(after, 0.75)],
    }
    common = hit.sum(0) >= QUORUM
    out["faces_found_by_20_models"] = int(common.sum())
    res = np.stack([offsets(np.nan_to_num(boxes[a][common], nan=1.0), faces[common]) for a in range(n_models)])
    res[~hit[:, common]] = np.nan
    res -= np.nanmean(res, 1, keepdims=True)
    face = np.nanmean(res, 0)
    within = res - face
    count = hit[:, common].sum(0)
    noise = np.nanmean(np.nansum(within**2, 0) / (count[:, None] - 1), 0)
    shared = (face.var(0, ddof=1) - noise * np.mean(1 / count)).clip(0)
    out["offset_sd_shared_by_detectors"] = np.sqrt(shared).round(4).tolist()
    out["offset_sd_between_detectors"] = np.sqrt(noise).round(4).tolist()
    out["shared_share_of_variance_percent"] = (100 * shared / (shared + noise)).round(1).tolist()

    centre = np.nanmedian(boxes[:, common], 0)
    agree = diagonal(centre, faces[common])
    fams = np.array([family(k) for k in keys])
    idx = [(a, b) for a, b in combinations(range(n_models), 2) if fams[a] != fams[b]]
    pick = [idx[i] for i in rng.permutation(len(idx))[:60]]
    between = np.nanmean([diagonal(boxes[a][common], boxes[b][common]) for a, b in pick], 0)
    single = np.nanmean(after[:, common], 0)
    out["on_common_faces"] = {
        "mean_iou_detector_to_label": round(float(np.nanmean(single)), 3),
        "mean_iou_detector_to_detector_other_family": round(float(np.nanmean(between)), 3),
        "mean_iou_detector_median_to_label": round(float(agree.mean()), 3),
        "median_box_at_or_above_0.75_percent": round(float((agree >= 0.75).mean()) * 100, 2),
        "single_detector_at_or_above_0.75_percent": round(float(np.nanmean(np.where(hit[:, common], after[:, common] >= 0.75, np.nan))) * 100, 2),
    }
    design = np.column_stack([np.ones(common.sum()), np.log(np.sqrt(centre[:, 2] * centre[:, 3])), np.log(centre[:, 2] / centre[:, 3])])
    return out, (design, face, faces[common], centre)


def old_labels(split):
    path = assets.DATA / OLD[split]
    if split == "afw":
        doc = loadmat(path)["anno"]
        table = {str(r[0].item()): np.stack([v.astype("d").reshape(4) for v in r[1][0]]) for r in doc}
    else:
        doc = loadmat(path, simplify_cells=True)["Annotations"]
        table = {r["imgname"]: r["objects"].astype("d").reshape(-1, 4) for r in doc}
    for b in table.values():
        b[:, 2:] -= b[:, :2]
        b[:, :2] -= 1.0
    return table


def two_labellings(split):
    """Part 3: the older annotation of the same faces, read as if it were a detector."""
    old = old_labels(split)
    rows = {}
    for stage in ("primary", "confirm"):
        truth = getattr(panels, stage).ground_truth(split)
        a, b = [], []
        for name, (box, valid) in truth.items():
            i, j = mutual(old[name], box[valid])
            a.append(old[name][i])
            b.append(box[valid][j])
        rows[stage] = np.concatenate(a), np.concatenate(b)
    rule = np.median(offsets(*rows["primary"]), 0)
    first, second = rows["confirm"]
    before, after = diagonal(first, second), diagonal(move(first, rule), second)
    return {
        "rule_old_to_revised": rule.round(4).tolist(),
        "rule_iou": round(rule_iou(rule), 3),
        "faces": len(first),
        "median_iou": [round(float(np.median(before)), 3), round(float(np.median(after)), 3)],
        "at_or_above_0.75_percent": [round(float((before >= 0.75).mean()) * 100, 2), round(float((after >= 0.75).mean()) * 100, 2)],
        "residual_sd_after_rule": offsets(move(first, rule), second).std(0, ddof=1).round(4).tolist(),
    }


def main():
    rng = np.random.default_rng(20261225)
    table = rules(64)
    out = {
        "scope": "Descriptive. Saved detections of 26 WIDER-trained detectors on cohorts opened earlier; rules fitted on the first 64 primary images per source, everything else measured on the confirmation cohort.",
        "vectors": vectors(),
        "anatomy": {},
        "geometry_r2": {},
        "two_labellings": {s: two_labellings(s) for s in OLD},
    }
    for s in panels.SPLITS:
        fit = anatomy("primary", s, table, rng)[1]
        out["anatomy"][s], test = anatomy("confirm", s, table, rng)
        coef = np.linalg.lstsq(fit[0], fit[1], rcond=None)[0]
        err = test[1] - test[0] @ coef
        base = test[1] - fit[1].mean(0)
        out["geometry_r2"][s] = (1 - (err**2).sum(0) / (base**2).sum(0)).round(3).tolist()
        print(s, json.dumps(out["anatomy"][s]), flush=True)
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "result.json").write_text(json.dumps(out, indent=1) + "\n")
    for k in ("vectors", "geometry_r2", "two_labellings"):
        print(k, json.dumps(out[k]))


if __name__ == "__main__":
    main()
