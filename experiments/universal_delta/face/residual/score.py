"""Re-evaluate fixed historical post-NMS candidates under their own delta estimates."""

from __future__ import annotations

import csv
from time import perf_counter

import numpy as np

from experiments.frontier.wider_ap import annotations
from experiments.selective.explore import warm
from experiments.selective.public import pg_metrics, results

from ...common import digest, read, save
from . import capture, operator

DRAWS = 4000
SEED = 331642
EXPECTED = {"start": 85.5760, "robust": 85.6226}


def estimate(k, methods, ratios, gt, sampler, counts):
    if capture.origin(k) != methods["source"]["source"]:
        raise ValueError("Changed source")
    with np.load(capture.old_path(k), allow_pickle=False) as z:
        if set(z.files) != set(gt):
            raise ValueError("Frame mismatch")
        x = {name: z[name] for name in gt}
    if max(a[:, 4].max(initial=0.0) for a in x.values()) > 1 or not all(
        np.isfinite(a).all() for a in x.values()
    ):
        raise ValueError("Bad cache")
    stats = {}
    for h, action in methods["actions"].items():
        t0 = perf_counter()
        moved = operator.transform(x, ratios, methods["regression"], action)
        elapsed = perf_counter() - t0
        if any(
            len(y) != len(x[n]) or np.any(np.diff(y[:, 4]) > 0)
            for n, y in moved.items()
        ):
            raise ValueError("Changed candidates")
        if not action.get("confidence") or action.get("preserve"):
            for name, v in moved.items():
                np.testing.assert_array_equal(x[name][:, 4], v[:, 4])
        data, trace = pg_metrics.evidence(
            list(moved.values()), list(gt.values()), list(map(len, moved.values()))
        )
        samples = 100 * np.stack([sampler.sample(data, i) for i in (50, 75)], axis=1)
        actual = pg_metrics.summarize(data, counts)
        np.testing.assert_allclose(
            samples[0],
            [[100 * actual[v][a] for a in pg_metrics.LEVELS] for v in ("AP50", "AP75")],
            rtol=0,
            atol=1.0e-9,
        )
        if h == "source":
            if abs(EXPECTED[k] - samples[0, 0, 2]) > 0.00011:
                raise ValueError(("Earlier result changed", k, samples[0]))
            original = samples
        if h == "mean":
            expected = samples
        diff = samples - original
        stats[h] = {
            "ap": samples[0].tolist(),
            "pp": diff[0].tolist(),
            "lower95": np.quantile(diff[1:], 0.025, axis=0).tolist(),
            "upper95": np.quantile(diff[1:], 0.975, axis=0).tolist(),
            "distribution_hash": trace,
            "seconds_cpu_post_only": elapsed,
        }
        if h in ("mean_rank", "joint"):
            z = samples - expected
            stats[h]["vs_mean"] = {
                "pp": z[0].tolist(),
                "lower95": np.quantile(z[1:], 0.025, axis=0).tolist(),
                "upper95": np.quantile(z[1:], 0.975, axis=0).tolist(),
            }
        print(
            k,
            h,
            np.round(samples[0][0], 4).tolist(),
            round(float(samples[0, 1, 2]), 3),
            flush=True,
        )
    return stats


def main():
    locked = read(operator.LOCK)
    if locked["method"] != digest(operator.__file__) or locked["plan"] != digest(
        operator.PLAN
    ):
        raise ValueError("Protocol drift")
    names, counts = results.references()
    gt = annotations()
    if list(gt) != names:
        raise ValueError("Wrong order")
    sampler = pg_metrics.Sampler(names, counts, "event", DRAWS, SEED)
    shapes = warm.shapes()
    ratios = {name: 640 / max(shapes[name]) for name in names}
    data = {
        k: estimate(k, v, ratios, gt, sampler, counts)
        for k, v in locked["records"].items()
    }
    path = operator.REPORT / "scores.csv"
    with path.open("w", newline="") as stream:
        w = csv.writer(stream)
        w.writerow(
            [
                "historical",
                "method",
                "easy50",
                "medium50",
                "hard50",
                "easy75",
                "medium75",
                "hard75",
            ]
        )
        for k, v in data.items():
            for a, r in v.items():
                w.writerow([k, a, *r["ap"][0], *r["ap"][1]])
    save(
        operator.REPORT / "result.json",
        {
            "fit": digest(operator.LOCK),
            "score": digest(__file__),
            "csv": digest(path),
            "data": data,
            "seed": SEED,
            "draws": DRAWS,
            "scope": "Exploration on frozen previous validation rows, no fresh benchmark. Correcting after suppression has additional CPU costs. Training and gain selection use 224 and 96 official training frames. These may have been used by the earlier detector. Keep every arm including failed and nonselected hypotheses.",
        },
        once=True,
    )


if __name__ == "__main__":
    main()
