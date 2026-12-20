"""Paired v1 vs portrait evaluation. Keeps v1 weights and reports intact."""

import itertools
import json
import tempfile
import time
from pathlib import Path

from app import Pipeline
from curate import BINS
from dataset import SEED, decode, images, partitions
from engine import DATA, REPORTS, np
from evaluate import age_quality, bootstrap, identification
from protocol import trials
from train import cutoff, open_scores, prototypes


def timed(pipes, queries):
    rng = np.random.default_rng(SEED + 8)
    ix = rng.choice(queries, 160, replace=False)
    wanted = set(ix)
    frames = {i: decode(raw) for i, (_, _, raw) in enumerate(images()) if i in wanted}
    timings = {k: [] for k in pipes}
    for i in [*ix[:10], *ix]:
        for key in rng.permutation(list(pipes)):
            pipe = pipes[key]
            start = time.perf_counter_ns()
            results = pipe.analyze(frames[i])
            elapsed = (time.perf_counter_ns() - start) / 1e6
            valid = len(results) == 1 and results[0]["estimated_age"] is not None
            timings[key].append((elapsed, valid))
    common = np.all([np.array(r[10:])[:, 1] for r in timings.values()], axis=0)
    report = {"common": int(common.sum()), "queries": len(ix), "warmup": 10}
    for name, r in timings.items():
        ms, valid = np.asarray(r[10:]).T
        report[name] = {
            "median_ms": float(np.median(ms[common])),
            "p95_ms": float(np.percentile(ms[common], 95)),
            "single_usable": int(valid.sum()),
        }
    return report


def evaluate():
    with np.load(DATA / "portraits.npz") as f:
        ids, y = f["ids"], f["ages"]
    cases = list(trials(ids))
    test = partitions(ids)[-1]
    people = np.concatenate([ids[q[labels >= 0]] for _, q, labels in cases[1:]])
    report = {"test_photos": len(test)}
    correct, estimates, pipes = {}, {}, {}
    with tempfile.TemporaryDirectory() as tmp:
        for name, filename in [
            ("fast", "features_int8"),
            ("fp32", "features_scrfd"),
            ("portrait", "portraits"),
        ]:
            pipe = Pipeline(Path(tmp) / "unused.npz", fp32=name == "fp32", portrait=name == "portrait")
            pipes[name] = pipe
            heads = pipe.heads
            with np.load(DATA / (filename + ".npz")) as f:
                if not (np.array_equal(f["ids"], ids) and np.array_equal(f["ages"], y)):
                    raise ValueError("Feature cache and split metadata mismatch")
                v, z = f["v"], f["z"]
                if name == "portrait":
                    valid = f["score"] > 0
                    pred = heads.estimate(v, z)
                else:
                    valid = np.isfinite(f["base"])
                    pred = heads.estimate(v, z, f["base"])
            pred[~valid] = np.nan
            desc = heads.descriptor(v)
            cal_scores, labels = open_scores(desc, cases[0], valid, heads.params["pair_weights"])
            assert heads.threshold == cutoff(cal_scores[labels < 0].max(1), 0.01)
            tests = [open_scores(desc, case, valid, heads.params["pair_weights"]) for case in cases[1:]]
            s, labels = map(np.concatenate, zip(*tests))
            metrics, correct[name] = identification(s, labels, heads.threshold)
            estimates[name] = pred
            subset = test[valid[test]]
            report[name] = {
                "id": metrics,
                "age": age_quality(y[subset], pred[subset], heads.radius),
                "head_sha256": heads.version,
            }
            gallery = prototypes(desc, cases[1][0], valid)
            pipe.db = {str(j): v for j, v in enumerate(gallery)}
        common = test[np.all([np.isfinite(p[test]) for p in estimates.values()], axis=0)]
        for name, p in estimates.items():
            report[name]["common_age"] = age_quality(y[common], p[common])
            report[name]["groups"] = {}
            for lo, hi in itertools.pairwise(BINS):
                group = common[(y[common] >= lo) & (y[common] < hi)]
                report[name]["groups"][f"{lo}-{hi - 1}"] = age_quality(y[group], p[group])
            if name != "portrait":
                report[name]["portrait_minus_baseline"] = {
                    "rank1_dir": bootstrap(correct["portrait"].astype(float) - correct[name], people),
                    "age_mae": bootstrap(
                        (
                            np.abs(estimates["portrait"][common] - y[common])
                            - np.abs(p[common] - y[common])
                        )[:, None],
                        ids[common],
                    ),
                }
            print(name, report[name]["id"], report[name]["common_age"]["mae"], flush=True)
        report["timing"] = timed(pipes, cases[1][1])
    (REPORTS / "portrait.json").write_text(json.dumps(report, indent=2) + "\n")
    print(report["timing"])


if __name__ == "__main__":
    evaluate()
