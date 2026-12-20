"""Second dev-only stage. Fit signed relative edge bias separately for width and height."""

import json

import numpy as np

from .base import OUT, ROOT, export, source
from .fit import objective, tune


def estimate(data):
    result = np.zeros((2, 2))
    for a in range(2):
        b = 2 + 4 * a
        v = data[
            (data[:, 36] == a)
            & (data[:, 38] > 0)
            & (data[:, 37] >= 0.4)
            & (data[:, 41] >= 10)
            & (data[:, 39] > 0)
        ]
        size = v[:, b : b + 2] + v[:, b + 2 : b + 4]
        residual = v[:, 31:33] + v[:, 33:35]
        result[a] = np.median(residual / size.clip(0.2), axis=0)
    return result


def adjust(op, estimate, x, y):
    result = op.copy()
    for a in range(2):
        for axis, g in enumerate((x, y)):
            j = 2 + 4 * a + axis
            for col in (j, j + 2):
                result[:, j, col] += 0.5 * g * estimate[a, axis]
                result[:, j + 2, col] += 0.5 * g * estimate[a, axis]
    return result


def run():
    with np.load(ROOT / "motion.npz") as f:
        arms = dict(f)
    center = arms["selected"]
    size = estimate(source())
    grid = {
        (x, y): adjust(center, size, x, y)
        for x in (-0.5, 0.0, 0.25, 0.5, 0.75, 1.0, 1.25)
        for y in (-0.5, 0.0, 0.5, 1.0, 1.5)
    }
    scores = tune(grid)
    previous = json.loads((OUT / "motion.json").read_text())
    ref = np.maximum(previous["height_ap"]["start"], previous["height_ap"]["stock"])
    rank = {pair: objective(ap, ref) for pair, ap in scores.items()}
    chosen = max(rank, key=rank.get)
    x, y = chosen
    prev = arms
    arms = {k: adjust(v, size, x, y) for k, v in prev.items()}
    arms.update(
        {
            "stock": prev["stock"],
            "start": prev["start"],
            "motion": center,
            "size_only": arms["stock"],
            "start_with_size": arms["start"],
            "width_only": grid[x, 0.0],
            "height_only": grid[0.0, y],
        }
    )
    np.savez(ROOT / "geometry.npz", **arms)
    summary = {
        "chosen": chosen,
        "relative_error": size.tolist(),
        "dev_ap": scores[chosen],
        "dev_rank": rank[chosen],
        "grid": [{"xy": k, "ap": v, "rank": rank[k]} for k, v in scores.items()],
        "export": export("geometry", arms["selected"]),
        "arms": list(arms),
    }
    (OUT / "geometry.json").write_text(json.dumps(summary, indent=2) + "\n")
    print("size", size, chosen, scores[chosen], rank[chosen], flush=True)


if __name__ == "__main__":
    run()
