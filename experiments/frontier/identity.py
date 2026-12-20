"""Strictly separate open-set identification (AgeDB) from LFW 1:1 verification."""

import json

import numpy as np
from sklearn.metrics import roc_auc_score

from engine import DATA, MODELS, unit
from evaluate import bootstrap, identification
from protocol import selected, trials
from silicon import SiliconHeads
from train import cutoff, open_scores

from .assets import LOCAL, OUT
from .face_cache import pairs


def uncertain(fast):
    scores = np.atleast_2d(fast)
    first = scores.max(1)
    second = np.partition(scores, -2, axis=1)[:, -2] if scores.shape[1] > 1 else -np.inf
    return (first < 0.45) | (first - second < 0.15)


def combine(fast, large):
    return 0.25 * fast + 0.75 * large


def gallery_cases():
    with np.load(DATA / "portraits.npz") as f:
        ids = f["ids"]
    head = SiliconHeads()
    indices = selected(ids)
    with np.load(LOCAL / "age_aligned.npz") as cache:
        assert np.array_equal(indices, cache["ix"])
        valid = np.zeros(len(ids), bool)
        valid[indices] = cache["valid"]
    cases = list(trials(ids))
    out = {}
    for name, filename in [("mbf", "aligned"), ("r100", "r100"), ("r50", "r50")]:
        file = LOCAL / f"age_{filename}.npz"
        if not file.is_file():
            continue
        with np.load(file) as cache:
            if not np.array_equal(cache["ix"], indices) or not np.array_equal(
                cache["valid"], valid[indices]
            ):
                raise ValueError("Unpaired crops")
            for mode in ["raw", "flip"]:
                x = np.zeros((len(ids), 512), "f")
                x[indices] = cache[mode]
                out[name + "_" + mode] = [open_scores(unit(x), t, valid)[0] for t in cases]
                if name == "mbf" and mode == "flip":
                    desc = head.descriptor(x)
                    out["native"] = [
                        open_scores(desc, t, valid, head.params["pair_weights"])[0] for t in cases
                    ]
    fast = out["native"]
    if "r100_flip" in out:
        # Secondary deployment ablation: eliminate the second R100 invocation.
        out["cascade_single"] = [
            np.where(uncertain(a)[:, None], combine(a, b), a) for a, b in zip(fast, out["r100_raw"])
        ]
        out["always_fused"] = [combine(a, b) for a, b in zip(fast, out["r100_flip"])]
        out["cascade"] = [
            np.where(uncertain(a)[:, None], b, a) for a, b in zip(fast, out["always_fused"])
        ]
    if "r50_flip" in out and "r100_flip" in out:
        out["r50_r100"] = [(a + b) / 2 for a, b in zip(out["r50_flip"], out["r100_flip"])]
        out["three_way"] = [combine(a, b) for a, b in zip(fast, out["r50_r100"])]
    return ids, cases, out


def identify():
    ids, cases, methods = gallery_cases()
    names = np.concatenate([ids[q[labels >= 0]] for _, q, labels in cases[1:]])
    y = np.concatenate([case[2] for case in cases[1:]])
    unknown = cases[0][2] < 0
    route = uncertain(np.vstack(methods["native"][1:]))
    result = {
        "calibration_impostors": int(unknown.sum()),
        "known": int((y >= 0).sum()),
        "unknown": int((y < 0).sum()),
        "fallback_known": float(route[y >= 0].mean()),
        "fallback_unknown": float(route[y < 0].mean()),
        "fallback_all": float(route.mean()),
        "targets": {},
    }
    for target in (0.01, 0.005):
        table = {}
        correct = {}
        for name, s in methods.items():
            threshold = cutoff(s[0][unknown].max(1), target)
            row, mask = identification(np.vstack(s[1:]), y, threshold)
            table[name] = row
            correct[name] = mask
        for a, b in [
            ("native", "mbf_flip"),
            ("cascade", "native"),
            ("cascade_single", "r100_raw"),
            ("cascade_single", "native"),
            ("cascade", "r100_flip"),
            ("three_way", "r100_flip"),
        ]:
            if a in correct and b in correct:
                table[a]["paired_minus_" + b] = bootstrap(correct[a].astype(float) - correct[b], names)
        result["targets"][str(target)] = table
    if "cascade" in methods:
        # Only thresholds from the calibration split enter the runtime.
        np.savez(
            MODELS / "cascade.npz",
            threshold=result["targets"]["0.005"]["cascade_single"]["threshold"],
            branch="r100_raw",
            head_version=SiliconHeads().version,
        )
    (OUT / "identity.json").write_text(json.dumps(result, indent=2) + "\n")
    for k, r in result["targets"]["0.005"].items():
        print(
            k,
            round(r["rank1"], 5),
            round(r["dir"], 5),
            r["false_positives"],
            r["wrong_name_when_known"],
            flush=True,
        )
    print("conditional", result["fallback_known"], result["fallback_unknown"])


def lfw_scores():
    rows = pairs()
    names = sorted({key for a, b, _, _ in rows for key in (a, b)})
    lookup = {n: i for i, n in enumerate(names)}
    left, right, y, fold = map(
        np.asarray, zip(*[(lookup[a], lookup[b], same, f) for a, b, same, f in rows])
    )
    similarities = {}
    for name, filename in [("mbf", "aligned"), ("r100", "r100"), ("r50", "r50")]:
        src = LOCAL / f"lfw_{filename}.npz"
        if not src.exists():
            continue
        with np.load(src) as f:
            if not (np.array_equal(f["ix"], np.arange(len(names))) and f["valid"].all()):
                raise ValueError("Unpaired LFW feature cache")
            for key in ("raw", "flip"):
                if key not in f:
                    continue
                v = unit(f[key])
                similarities[name + "_" + key] = np.einsum("ij,ij->i", v[left], v[right])
    if "r100_raw" in similarities:
        similarities["mbf_r100"] = combine(similarities["mbf_flip"], similarities["r100_raw"])
    if "r50_raw" in similarities and "r100_raw" in similarities:
        similarities["r50_r100"] = (similarities["r50_raw"] + similarities["r100_raw"]) * 0.5
    return similarities, y, fold


def best_threshold(score, y):
    # Test no observations on their own folds. A threshold can accept all, none or a whole score group.
    order = np.argsort(-score, kind="stable")
    s = score[order]
    accuracy = (~y).sum() + np.cumsum(2 * y[order].astype(int) - 1)
    ends = np.flatnonzero(np.r_[s[1:] != s[:-1], True])
    best = ends[accuracy[ends].argmax()]
    if accuracy[best] <= (~y).sum():
        return float(np.nextafter(s[0], np.float32(np.inf)))
    if best + 1 == len(s):
        return float(s[best])
    return float((float(s[best]) + float(s[best + 1])) / 2)


def verify():
    scores, y, fold = lfw_scores()
    report = {}
    for name, s in scores.items():
        cv = np.zeros(len(y), bool)
        acc = []
        for i in range(10):
            tr = fold != i
            t = best_threshold(s[tr], y[tr])
            cv[~tr] = s[~tr] >= t
            acc.append(float((cv[~tr] == y[~tr]).mean()))
        report[name] = {
            "accuracy": float(np.mean(acc)),
            "sd": float(np.std(acc, ddof=1)),
            "folds": acc,
            "fp": int((cv & ~y).sum()),
            "fn": int((~cv & y).sum()),
            "auc": float(roc_auc_score(y, s)),
        }
        for target in (0.01, 0.001):
            accept = np.zeros(len(y), bool)
            for i in range(10):
                t = cutoff(s[(fold != i) & ~y], target)
                accept[fold == i] = s[fold == i] >= t
            report[name][f"far_{target}"] = {
                "observed_far": float(accept[~y].mean()),
                "tar": float(accept[y].mean()),
            }
        print(name, round(report[name]["accuracy"], 6), report[name]["fp"], report[name]["fn"])
    (OUT / "lfw.json").write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    identify()
    verify()
