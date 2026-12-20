"""Train and score a geometry correction on the original disjoint WIDER partitions."""

import json
from concurrent.futures import ThreadPoolExecutor
from threading import local
from zipfile import ZipFile

from sklearn.linear_model import LogisticRegression, Ridge

from dataset import SEED, decode
from engine import DATA, MODELS, REPORTS, np
from native import NativeSCRFD
from silicon import attributes, raw_boxes, refine
from wider import ground_truth, match, overlap, summarize

state = local()


def detect(raw):
    if not hasattr(state, "net"):
        state.net = NativeSCRFD()
    return raw_boxes(state.net, decode(raw))


def collect():
    rng = np.random.default_rng(SEED)
    names = rng.permutation(list(ground_truth()))
    with ZipFile(DATA / "val.zip") as photos, ThreadPoolExecutor(3) as pool:
        for part, subset in (("dev", names[: len(names) // 5]), ("test", names[len(names) // 5 :])):
            data = {}
            for i, rows in enumerate(
                pool.map(detect, (photos.read("WIDER_val/images/" + n) for n in subset))
            ):
                data[subset[i]] = rows
                if i % 500 == 0:
                    print(part, i, flush=True)
            np.savez(DATA / f"wide_{part}.npz", **data)


def load(part, gt):
    names = np.random.default_rng(SEED).permutation(list(gt))
    cut = len(names) // 5
    expected = names[:cut] if part == "dev" else names[cut:]
    with np.load(DATA / f"wide_{part}.npz") as cache:
        if list(expected) != cache.files:
            raise ValueError("Missing or reordered WIDER split")
        return [(cache[key], gt[key]) for key in expected]


def fit(data):
    rows = []
    for r, g in data:
        if not len(r):
            continue
        iou = overlap(r, g)
        best = iou.argmax(1)
        delta = (g[best, :4] - r[:, :4]) / np.tile(r[:, 2:4], 2)
        rows.append((attributes(r), iou.max(1), delta, g[best, 4]))
    f, v, delta, invalid = map(np.concatenate, zip(*rows))
    f = f.astype(np.float64)
    pos = (v > 0.42) & (invalid == 0)
    reg = Ridge(alpha=4, fit_intercept=True).fit(f[pos, 1:18], delta[pos])
    box = np.vstack((reg.intercept_, reg.coef_.T))
    valid = (v < 0.5) | (invalid == 0)
    clf = LogisticRegression(C=0.5, max_iter=600).fit(f[valid, 1:], v[valid] >= 0.5)
    scorer = np.r_[clf.intercept_, clf.coef_[0]]
    return box.astype(np.float32), scorer.astype(np.float32)


def records(data, box, scorer):
    measures = []
    for r, g in data:
        measures.extend(match(refine(r, box, scorer), g))
    return measures


def calibrate():
    dev = load("dev", ground_truth())
    # Every score used to choose a threshold comes from a held-out calibration fold.
    oof = []
    for k in range(3):
        params = fit([item for i, item in enumerate(dev) if i % 3 != k])
        oof += records(dev[k::3], *params)
    total = sum(sum(g[:, 4] == 0) for r, g in dev)
    # Favor precision in crowds where a false box would invoke an unnecessary encoder.
    # Pick from a predeclared grid on dev only, retain max-F1 as a control.
    best = summarize(oof, total)
    grid = [summarize(oof, total, float(t / 100)) for t in range(20, 51)]
    info = max((r for r in grid if r["precision"] >= 0.84), key=lambda r: r["f1"], default=best)
    info["unconstrained"] = best
    print(info, flush=True)
    box, scorer = fit(dev)
    np.savez(MODELS / "wide.npz", box=box, scorer=scorer, threshold=info["threshold"])
    (REPORTS / "wide_calibration.json").write_text(json.dumps(info, indent=2) + "\n")


def evaluate():
    test = load("test", ground_truth())
    with np.load(MODELS / "wide.npz") as m:
        scores = records(test, m["box"], m["scorer"])
        info = summarize(scores, sum(sum(g[:, 4] == 0) for r, g in test), float(m["threshold"]))
    cal = json.loads((REPORTS / "wide_calibration.json").read_text())
    info["unconstrained"] = summarize(scores, info["valid_faces"], cal["unconstrained"]["threshold"])
    print(info)
    (REPORTS / "wide_native.json").write_text(json.dumps(info, indent=2) + "\n")


if __name__ == "__main__":
    import sys

    if "--cached" not in sys.argv:
        collect()
    calibrate()
    evaluate()
