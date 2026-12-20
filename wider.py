"""Local AP50 / F1 comparison on WIDER FACE validation. Not the official WIDER protocol."""

import json
import time
from zipfile import ZipFile

from dataset import SEED, decode
from engine import DATA, REPORTS, Crowd, Detector, np

NAMES = ("scrfd", "yunet", "yolo")


def ground_truth():
    with ZipFile(DATA / "split.zip") as z:
        lines = iter(z.read("wider_face_split/wider_face_val_bbx_gt.txt").decode().splitlines())
    result = {}
    for name in lines:
        assert name.endswith(".jpg")
        rows = [list(map(int, next(lines).split())) for _ in range(int(next(lines)))]
        result[name] = np.array(rows, np.float32)[:, [0, 1, 2, 3, 7]]
    return result


def overlap(a, b):
    a, b = a[:, None, :4], b[None, :, :4]
    tl = np.maximum(a[..., :2], b[..., :2])
    br = np.minimum(a[..., :2] + a[..., 2:], b[..., :2] + b[..., 2:])
    inter = np.maximum(0, br - tl).prod(axis=-1)
    return inter / np.maximum(1e-6, a[..., 2:].prod(-1) + b[..., 2:].prod(-1) - inter)


def collect(gt, extra=False):
    keys = ("int8", "crowd") if extra else NAMES
    detectors = [Crowd(0.05) if n == "crowd" else Detector(n, 640, 0.05) for n in keys]
    filename = "optimized.jsonl" if extra else "predictions.jsonl"
    rng = np.random.default_rng(SEED)
    with ZipFile(DATA / "val.zip") as z, (DATA / filename).open("w") as out:
        for i, name in enumerate(rng.permutation(list(gt))):
            image = decode(z.read("WIDER_val/images/" + name))
            if not i:
                for d in detectors:
                    d(image)
            result = {}
            for j in rng.permutation(len(keys)):
                start = time.perf_counter_ns()
                rows = detectors[j](image)
                ms = (time.perf_counter_ns() - start) / 1e6
                result[keys[j]] = [ms, rows.tolist()]
            out.write(json.dumps([name, result]) + "\n")
            if i % 100 == 0:
                out.flush()
                print(i, flush=True)


def match(boxes, truth):
    valid = truth[:, 4] == 0
    choices = overlap(boxes, truth)
    # Most low-scoring candidates miss every face. Handle these in one step.
    missed = (choices < 0.5).all(1)
    taken = np.zeros(len(truth), bool)
    values = [[score, 0] for score in boxes[missed, -1]]
    for i in np.argsort(-boxes[:, -1]):
        if missed[i]:
            continue
        good = (choices[i] >= 0.5) & valid
        free = good & ~taken
        if free.any():
            taken[np.argmax(choices[i] * free)] = True
            values.append([boxes[i, -1], 1])
        elif good.any() or not np.any((choices[i] >= 0.5) & ~valid):
            values.append([boxes[i, -1], 0])
    return values


def summarize(records, n, threshold=None):
    vals = np.array(records)
    ordered = vals[np.argsort(-vals[:, 0], kind="stable")]
    score, good = ordered.T
    tp = good.cumsum()
    prec, rec = tp / np.arange(1, len(tp) + 1), tp / n
    f1 = 2 * tp / (n + np.arange(1, len(tp) + 1))
    ap = np.sum(np.diff(np.r_[0.0, rec]) * np.maximum.accumulate(prec[::-1])[::-1])
    if threshold is None:
        # Scores may tie after quantization. A cutoff accepts the whole tie group.
        ends = np.flatnonzero(np.r_[score[:-1] != score[1:], True])
        threshold = float(score[ends[np.argmax(f1[ends])]])
    ix = int((score >= threshold).sum()) - 1
    return {
        "ap50": float(ap),
        "threshold": threshold,
        "f1": float(f1[ix]) if ix >= 0 else 0.0,
        "precision": float(prec[ix]) if ix >= 0 else 0.0,
        "recall": float(rec[ix]) if ix >= 0 else 0.0,
        "valid_faces": int(n),
    }


def evaluate(gt):
    names = list(np.random.default_rng(SEED).permutation(list(gt)))
    cut = len(names) // 5
    report = {
        "calibration_images": cut,
        "test_images": len(names) - cut,
        "size": 640,
        "crowd_sizes": [320, 1024],
        "pre_filter": 0.05,
    }
    for filename, keys in [("predictions.jsonl", NAMES), ("optimized.jsonl", ("int8", "crowd"))]:
        stats = {key: [[], []] for key in keys}
        times = {key: [] for key in keys}
        totals = [0, 0]
        with (DATA / filename).open() as f:
            for expected, line in zip(names, f, strict=True):
                name, record = json.loads(line)
                assert name == expected
                split = int(len(times[keys[0]]) >= cut)
                totals[split] += (gt[name][:, 4] == 0).sum()
                for key in keys:
                    ms, boxes = record[key]
                    times[key].append(ms)
                    stats[key][split].extend(match(np.asarray(boxes).reshape(-1, 15), gt[name]))
        for key in keys:
            threshold = summarize(stats[key][0], totals[0])["threshold"]
            summary = summarize(stats[key][1], totals[1], threshold)
            test_ms = times[key][cut:]
            report[key] = dict(
                **summary, p50_ms=float(np.median(test_ms)), p95_ms=float(np.percentile(test_ms, 95))
            )
    REPORTS.mkdir(exist_ok=True)
    (REPORTS / "detection.json").write_text(json.dumps(report, indent=2) + "\n")
    print(report)


if __name__ == "__main__":
    import sys

    truth = ground_truth()
    if "--extra-only" in sys.argv:
        collect(truth, True)
    else:
        if "--cached" not in sys.argv:
            collect(truth)
            collect(truth, True)
        evaluate(truth)
