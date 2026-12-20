"""Paired image bootstrap of fixed-threshold WIDER results, plus a 640px control."""

import json

from dataset import SEED
from engine import DATA, MODELS, REPORTS, np
from silicon import refine
from wide_bench import load
from wider import ground_truth, match, summarize


def counts(rows, truth, threshold):
    matched = match(rows[rows[:, -1] >= threshold], truth)
    return [sum(ok for _, ok in matched), len(matched), int((truth[:, 4] == 0).sum())]


def metric(x):
    tp, pred, total = x.T
    return np.column_stack([tp / pred, tp / total, 2 * tp / (pred + total)])


def run():
    gt = ground_truth()
    baseline = json.loads((REPORTS / "detection.json").read_text())
    with np.load(MODELS / "wide.npz") as m:
        box, scorer, threshold = m["box"], m["scorer"], float(m["threshold"])
    native = load("test", gt)
    names = np.random.default_rng(SEED).permutation(list(gt))
    observations = {k: [] for k in ("silicon", "yunet", "yolo")}
    same_resolution = []
    with (DATA / "predictions.jsonl").open() as f:
        for i, (expected, line) in enumerate(zip(names, f, strict=True)):
            if i < len(names) // 5:
                continue
            name, cached = json.loads(line)
            if name != expected:
                raise ValueError("WIDER order mismatch")
            rows, truth = native[i - len(names) // 5]
            observations["silicon"].append(counts(refine(rows, box, scorer), truth, threshold))
            for key in ["yunet", "yolo"]:
                r = np.asarray(cached[key][1]).reshape(-1, 15)
                observations[key].append(counts(r, truth, baseline[key]["threshold"]))
            control = np.asarray(cached["scrfd"][1], np.float32).reshape(-1, 15)
            same_resolution.extend(match(refine(control, box, scorer), truth))
    samples = np.random.default_rng(SEED + 1).integers(
        0, len(native), size=(2000, len(native)), dtype=np.int32
    )
    result = {"replicates": len(samples), "images": len(native)}
    stats = {}
    for key, data in observations.items():
        x = np.asarray(data)
        stats[key] = metric(np.vstack([x[s].sum(1) for s in np.array_split(samples, 20)]))
        result[key] = {"tp_predicted_valid": x.sum(0).tolist()}
    for key in ("yunet", "yolo"):
        ci = np.percentile(stats["silicon"] - stats[key], [2.5, 97.5], axis=0)
        result[key]["native_delta_ci95"] = dict(zip(("precision", "recall", "f1"), ci.T.tolist()))
    result["control_640"] = summarize(
        same_resolution, result["silicon"]["tp_predicted_valid"][2], threshold
    )
    print(result)
    (REPORTS / "wide_audit.json").write_text(json.dumps(result, indent=2) + "\n")


if __name__ == "__main__":
    run()
