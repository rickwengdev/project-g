"""On PASCAL-Faces, compare calibrated detectors with the older human annotation, face by face.

Both are scored against the revised annotation on the confirmation cohort, on the
same faces. Intervals resample images. Descriptive: the two annotation versions
are not independent teams, and both cohorts were opened earlier.
"""

import json

import numpy as np

from experiments.selective.finalset import panels

from .study import OUT, diagonal, move, mutual, offsets, old_labels, pairs, rules

SPLIT = "pascal"


def old_boxes(stage):
    """Older boxes aligned with the valid revised faces of a cohort, NaN where there is none."""
    old = old_labels(SPLIT)
    truth = getattr(panels, stage).ground_truth(SPLIT)
    rows, image = [], []
    for n, name in enumerate(sorted(truth)):
        box, valid = truth[name]
        out = np.full((int(valid.sum()), 4), np.nan)
        i, j = mutual(old[name], box[valid])
        out[j] = old[name][i]
        rows.append(out)
        image += [n] * len(out)
    return np.concatenate(rows), np.array(image)


def main():
    rng = np.random.default_rng(20261226)
    table = rules(64)
    first, _ = old_boxes("primary")
    _, faces_fit, _, _ = pairs("primary", SPLIT, table)
    ok = np.isfinite(first[:, 0])
    rule = np.median(offsets(first[ok], faces_fit[ok]), 0)
    keys, faces, boxes, raw = pairs("confirm", SPLIT, table)
    old, image = old_boxes("confirm")
    seen = np.isfinite(old[:, 0]) & (np.isfinite(boxes[:, :, 0]).sum(0) >= 20)
    human = diagonal(move(old, rule), faces)[seen]
    human_raw = diagonal(old, faces)[seen]
    each = np.stack([diagonal(b, faces) for b in boxes])[:, seen]
    uncal = np.stack([diagonal(b, faces) for b in raw])[:, seen]
    centre = diagonal(np.nanmedian(boxes, 0), faces)[seen]
    to_old = np.stack([diagonal(b, move(old, rule)) for b in boxes])[:, seen]
    image = image[seen]
    ids = np.unique(image)
    member = [np.flatnonzero(image == i) for i in ids]

    def rate(x, level, pick):
        return 100 * float(np.nanmean(x[..., pick] >= level if x.ndim == 1 else np.where(np.isfinite(x[:, pick]), x[:, pick] >= level, np.nan)))

    def table_row(level):
        draws = []
        for _ in range(4000):
            pick = np.concatenate([member[i] for i in rng.integers(len(ids), size=len(ids))])
            draws.append([rate(human, level, pick), rate(each, level, pick), rate(centre, level, pick)])
        d = np.array(draws)
        everything = np.arange(len(image))
        point = [rate(human, level, everything), rate(each, level, everything), rate(centre, level, everything)]
        gap = d[:, 1] - d[:, 0]
        return {
            "older_human_labels": round(point[0], 2),
            "one_detector_after_rule": round(point[1], 2),
            "median_of_26_detectors": round(point[2], 2),
            "detector_minus_human": [round(point[1] - point[0], 2), *np.quantile(gap, [0.025, 0.975]).round(2).tolist()],
        }

    out = {
        "faces": int(seen.sum()),
        "images": int(len(ids)),
        "rule_old_to_revised": rule.round(4).tolist(),
        "median_iou_to_revised": {
            "older_human_labels_raw": round(float(np.median(human_raw)), 3),
            "older_human_labels_after_rule": round(float(np.median(human)), 3),
            "one_detector_before_rule": round(float(np.nanmedian(uncal)), 3),
            "one_detector_after_rule": round(float(np.nanmedian(each)), 3),
        },
        "share_at_or_above_0.75": table_row(0.75),
        "share_at_or_above_0.50": table_row(0.5),
        "median_iou_detector_to_older_labels_after_both_rules": round(float(np.nanmedian(to_old)), 3),
        "best_single_detector_at_0.75": round(float(max(np.nanmean(np.where(np.isfinite(e), e >= 0.75, np.nan)) for e in each)) * 100, 2),
        "worst_single_detector_at_0.75": round(float(min(np.nanmean(np.where(np.isfinite(e), e >= 0.75, np.nan)) for e in each)) * 100, 2),
    }
    (OUT / "humans.json").write_text(json.dumps(out, indent=1) + "\n")
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
