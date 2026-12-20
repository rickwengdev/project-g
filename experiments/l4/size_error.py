"""Descriptive signed size residuals on fixed detections. No refitting."""

import numpy as np

from .capture import load
from .common import OUT, ZERO, examples, finish, save
from .novel import ground_truth as fddb
from .panels import ground_truth
from .registry import ADAPTERS, FILES, variants
from .sensitivity import across


def measure_residual(k, s, gt):
    x, _, _ = load(k, s)
    m = ADAPTERS[k]
    response = []
    params = variants()["size"]
    for key, cache in x.items():
        base = m.replay(k, cache, ZERO)
        moved = m.replay(k, cache, params)
        np.testing.assert_array_equal(base[:, 4:], moved[:, 4:])
        # Pass the raw proposal ID through the NMS call. Do not let sizes
        # change the choice of a detection or of its target for this diagnostic.
        if not len(base):
            continue
        indexed = base.copy()
        indexed[:, 5] = np.arange(len(base))
        chosen = finish(indexed)
        chosen = chosen[chosen[:, 4] >= 0.5]
        boxes, valid = gt[key]
        if not len(boxes):
            continue
        for row in chosen:
            idx = int(row[5])
            r = examples(row[None], boxes, valid)
            if not len(r) or r[0, 2] < 0.4:
                continue
            c = boxes[:, :2] + boxes[:, 2:] / 2
            size = boxes[:, 2:]
            center = row[:2] + row[2:4] * 0.5
            # Recover the already-selected target. All matching uses inclusive pixels.
            target_center = center + row[2:4] * r[0, 5:7]
            target_sz = row[2:4] * r[0, 7:9]
            j = np.argmin(((c - target_center) ** 2 + (size - target_sz) ** 2).sum(1))
            new = examples(moved[idx : idx + 1], boxes[j : j + 1], np.ones(1, bool))
            if not len(new):
                raise ValueError(key)
            response.append(
                [*r[0, 7:9], r[0, 2], new[0, 2], *(moved[idx, 2:4] / row[2:4])]
            )
    a = np.asarray(response)
    return {
        "pairs": len(a),
        "target_over_base_wh": np.median(a[:, :2], axis=0).tolist(),
        "moved_over_base_wh": np.median(a[:, 4:], axis=0).tolist(),
        "mean_iou_delta_pp": float(np.mean(a[:, 3] - a[:, 2]) * 100),
        "regressed_at_50": int(((a[:, 2] >= 0.5) & (a[:, 3] < 0.5)).sum()),
        "gained_at_50": int(((a[:, 2] < 0.5) & (a[:, 3] >= 0.5)).sum()),
    }


def run():
    result = {}
    for s, gt in [
        ("ufdd", ground_truth("ufdd")),
        ("oi", ground_truth("oi")),
        ("fddb256", fddb()),
    ]:
        rec = {k: measure_residual(k, s, gt) for k in FILES}
        fields = ["target_over_base_wh", "moved_over_base_wh", "mean_iou_delta_pp"]
        stats = {f: across({k: r[f] for k, r in rec.items()}).tolist() for f in fields}
        result[s] = {"models": rec, "macro": stats}
        print(s, stats, flush=True)
    save(OUT / "size_error.json", result)


if __name__ == "__main__":
    run()
