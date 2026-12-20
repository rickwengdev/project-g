"""Held-out identification, unknown rejection, supervised adaptation and age error."""

import json
from functools import partial

from dataset import SEED, partitions
from engine import DATA, MODELS, REPORTS, cv2, np, unit
from model import Heads
from protocol import selected, trials
from train import cutoff, open_scores


def lbph(data, trial):
    e, q, labels = trial
    frames = dict(zip(data["ix"], data["gray"]))
    valid = np.linalg.norm(data["yunet"], axis=1) > 0
    model = cv2.face.LBPHFaceRecognizer_create()
    pairs = [(j, frames[k]) for j, refs in enumerate(e) for k in refs if valid[k]]
    ys, xs = zip(*pairs)
    model.train(list(xs), np.array(ys, np.int32))
    s = np.full((len(q), len(e)), -np.inf, np.float32)
    for i, k in enumerate(q):
        if valid[k]:
            j, dist = model.predict(frames[k])
            s[i, j] = -dist
    return s, labels


def identification(s, labels, threshold):
    known = labels >= 0
    top = s.max(1)
    accepted = top >= threshold
    correct = (s.argmax(1) == labels) & np.isfinite(top)
    report = {
        "threshold": threshold,
        "known_probes": int(known.sum()),
        "unknown_probes": int((~known).sum()),
        "missed_known": int((known & ~np.isfinite(top)).sum()),
        "rank1": float(correct[known].mean()),
        "dir": float((accepted & correct)[known].mean()),
        "fpir": float(accepted[~known].mean()),
        "false_positives": int(accepted[~known].sum()),
        "wrong_name_when_known": int((~correct & accepted & known).sum()),
    }
    return report, np.stack((correct[known], (accepted & correct)[known]), axis=1)


def age_quality(truth, predicted, radius=None):
    err = np.abs(truth - predicted)
    report = {
        "n": len(err),
        "mae": float(err.mean()),
        "median_absolute_error": float(np.median(err)),
        "within_5": float((err <= 5).mean()),
        "bias": float((predicted - truth).mean()),
    }
    if radius is not None:
        report["radius"] = radius
        report["coverage"] = float((err <= radius).mean())
    return report


def bootstrap(diff, ids):
    rng = np.random.default_rng(SEED)
    names = np.unique(ids)
    counts = np.array([(ids == p).sum() for p in names])
    sums = np.stack([diff[ids == p].sum(0) for p in names])
    sampled = rng.integers(0, len(names), (2000, len(names)))
    means = sums[sampled].sum(1) / counts[sampled].sum(1)[:, None]
    return {"delta": diff.mean(0).tolist(), "ci95": np.percentile(means, [2.5, 97.5], axis=0).T.tolist()}


def evaluate(path):
    with np.load(path) as f:
        ids, ages, v, z, base = [f[k] for k in ("ids", "ages", "v", "z", "base")]
    with np.load(DATA / "references.npz") as f:
        ref = dict(f)
    assert np.array_equal(ref["ids"], ids) and np.array_equal(ref["ix"], selected(ids))
    valid = np.isfinite(base)
    head = Heads()
    cases = list(trials(ids))
    x = head.descriptor(v)
    methods = {
        "project_g": partial(open_scores, x, valid=valid, weights=head.params["pair_weights"]),
        "raw_mobilefacenet": partial(open_scores, unit(v), valid=valid),
        "yunet_sface": partial(
            open_scores, ref["yunet"], valid=np.linalg.norm(ref["yunet"], axis=1) > 0
        ),
        "yolo_sface": partial(open_scores, ref["yolo"], valid=np.linalg.norm(ref["yolo"], axis=1) > 0),
        "yunet_lbph": partial(lbph, ref),
    }
    fp_age = None
    fp_path = DATA / "features_scrfd.npz"
    if fp_path.exists() and (MODELS / "project_g_fp32.npz").exists():
        fp = Heads(MODELS / "project_g_fp32.npz")
        with np.load(fp_path) as fv:
            assert np.array_equal(ids, fv["ids"])
            fp_age = fp.estimate(fv["v"], fv["z"], fv["base"])
            methods["raw_mobilefacenet_fp32"] = partial(
                open_scores, unit(fv["v"]), valid=np.isfinite(fv["base"])
            )
            methods["project_g_fp32"] = partial(
                open_scores,
                fp.descriptor(fv["v"]),
                valid=np.isfinite(fv["base"]),
                weights=fp.params["pair_weights"],
            )
    result = {"head_sha256": head.version, "identity": {}, "paired_rank1_dir": {}, "age": {}}
    correct = {}
    for name, fn in methods.items():
        cal, labels = fn(cases[0])
        threshold = cutoff(cal[labels < 0].max(1), 0.01)
        if name == "project_g":
            assert threshold == head.threshold
        test_s, test_y = map(np.concatenate, zip(*(fn(c) for c in cases[1:])))
        summary, correct[name] = identification(test_s, test_y, threshold)
        result["identity"][name] = summary
    people = np.concatenate([ids[q[y >= 0]] for _, q, y in cases[1:]])
    for name, ok in correct.items():
        if name != "project_g":
            diff = correct["project_g"].astype(float) - ok
            result["paired_rank1_dir"][name] = bootstrap(diff, people)
    test = partitions(ids)[-1]
    ix = test[valid[test]]
    y_hat = head.estimate(v, z, base)
    ar = result["age"]
    ar["images"] = len(test)
    if fp_age is not None:
        fp_ix = test[np.isfinite(fp_age[test])]
        ar["project_g_fp32"] = age_quality(ages[fp_ix], fp_age[fp_ix], fp.radius)
    ar["project_g"] = age_quality(ages[ix], y_hat[ix], head.radius)
    ar["original"] = age_quality(ages[ix], base[ix])
    ar["groups"] = {}
    for lo, hi in ((0, 17), (18, 29), (30, 49), (50, 69), (70, 110)):
        group = ix[(ages[ix] >= lo) & (ages[ix] <= hi)]
        if len(group):
            ar["groups"][f"{lo}-{hi}"] = age_quality(ages[group], y_hat[group], head.radius)
    both = ix[np.isfinite(ref["age"][ix])]
    ar["caffe_subset"] = age_quality(ages[both], ref["age"][both])
    ar["project_g_subset"] = age_quality(ages[both], y_hat[both])
    print(json.dumps(result, indent=2))
    (REPORTS / "heldout.json").write_text(json.dumps(result, indent=2) + "\n")


if __name__ == "__main__":
    evaluate(DATA / "features_int8.npz")
