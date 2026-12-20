"""Paired, interleaved deployment timings using the same CPU and the same images."""

import json
import platform
import time
from zipfile import ZipFile

from baselines import SFace
from dataset import SEED, decode, images, partitions
from engine import DATA, REPORTS, Detector, cv2, np, ort, primary, unit
from evaluate import age_quality, bootstrap, identification
from protocol import trials
from silicon import CloseDetector, SiliconHeads, SymmetricEncoder, WideDetector
from train import open_scores, prototypes
from train_silicon import load_cache
from wider import ground_truth


def timed(frames, methods):
    rng = np.random.default_rng(SEED + 16)
    times = {name: [] for name in methods}
    for frame in frames[:10] + frames * 3:
        for name in rng.permutation(list(methods)):
            fn = methods[name]
            t = time.perf_counter_ns()
            ok = fn(frame)
            times[name].append(((time.perf_counter_ns() - t) / 1e6, ok))
    same = np.all([np.asarray(v[10:])[:, 1] for v in times.values()], axis=0)
    result = {"common": int(same.sum()), "n": len(frames), "warmup": 10, "rounds": 3}
    for name, rows in times.items():
        a = np.array(rows[10:])
        ms = a[:, 0]
        result[name] = {
            "median_ms": float(np.median(ms[same])),
            "p95_ms": float(np.percentile(ms[same], 95)),
            "mean_all_ms": float(ms.mean()),
            "usable": int(a[:, 1].sum()),
            "round_medians": [
                float(np.median(v[valid])) for v, valid in zip(np.split(ms, 3), np.split(same, 3))
            ],
            "round_p95": [
                float(np.percentile(v[valid], 95))
                for v, valid in zip(np.split(ms, 3), np.split(same, 3))
            ],
        }
    return result


def detector_timing():
    truth = ground_truth()
    report = json.loads((REPORTS / "detection.json").read_text())
    remaining = np.random.default_rng(SEED).permutation(list(truth))[len(truth) // 5 :]
    names = np.random.default_rng(SEED + 10).choice(remaining, 170, replace=False)
    with ZipFile(DATA / "val.zip") as archive:
        frames = [decode(archive.read("WIDER_val/images/" + n)) for n in names[10:]]
    models = {"silicon": WideDetector()}
    for name in ("yunet", "yolo"):
        threshold = float(np.nextafter(np.float32(report[name]["threshold"]), np.float32(0)))
        models[name] = Detector(name, 640, threshold)
    result = timed(frames, {k: lambda x, fn=fn: fn(x) is not None for k, fn in models.items()})
    (REPORTS / "silicon_detection_time.json").write_text(json.dumps(result, indent=2) + "\n")
    print(result, flush=True)


def verify():
    head = SiliconHeads()
    ids, ages, v, z, valid = load_cache()
    a = head.descriptor(v)
    cases = list(trials(ids))
    scores = []
    labels = []
    for case in cases[1:]:
        s, y = open_scores(a, case, valid, head.params["pair_weights"])
        scores.append(s)
        labels.append(y)
    s = np.vstack(scores)
    y = np.concatenate(labels)
    result = {"head_sha256": head.version}
    result["identity"], ok = identification(s, y, head.threshold)
    result["identity_1pct"], _ = identification(s, y, float(head.params["threshold_1pct"]))
    test = partitions(ids)[-1]
    subset = test[valid[test]]
    pred = head.estimate(v, z)
    result["age"] = age_quality(ages[subset], pred[subset], head.radius)
    result["test_photos"] = len(test)
    with np.load(DATA / "references.npz") as f:
        if not np.array_equal(f["ids"], ids):
            raise ValueError("AgeDB reference order changed")
        ref = dict(f)
    names = np.concatenate([ids[q[targets >= 0]] for _, q, targets in cases[1:]])
    result["against"] = {}
    for name in ("yunet", "yolo"):
        vectors = ref[name]
        ref_scores = [
            open_scores(vectors, case, np.linalg.norm(vectors, axis=1) > 0)[0] for case in cases
        ]
        from train import cutoff

        cut = cutoff(ref_scores[0][cases[0][2] < 0].max(1), 0.01)
        metrics, base = identification(np.vstack(ref_scores[1:]), y, cut)
        result["against"][name] = {
            "identity": metrics,
            "rank1_dir": bootstrap(ok.astype(float) - base, names),
        }
    common = subset[np.isfinite(ref["age"][subset])]
    result["caffe_subset"] = age_quality(ages[common], ref["age"][common])
    result["silicon_subset"] = age_quality(ages[common], pred[common])
    with np.load(DATA / "portraits.npz") as f:
        from portrait import PortraitHeads

        common = subset[f["score"][subset] > 0]
        prev = PortraitHeads().estimate(f["v"][common], f["z"][common])
        result["portrait_mae"] = float(np.mean(np.abs(prev - ages[common])))
        result["silicon_mae"] = float(np.mean(np.abs(pred[common] - ages[common])))
    (REPORTS / "silicon_heldout.json").write_text(json.dumps(result, indent=2) + "\n")
    print(result["identity"], result["age"], flush=True)


def identity_timing():
    ids, _, v, _, valid = load_cache()
    cases = list(trials(ids))
    e, q, _ = cases[1]
    subset = np.random.default_rng(SEED + 8).choice(q, 160, replace=False)
    wanted = set(subset)
    frames = {i: decode(raw) for i, (_, _, raw) in enumerate(images()) if i in wanted}
    sface = SFace()
    encoder = SymmetricEncoder()
    head = SiliconHeads()
    gallery = prototypes(head.descriptor(v), e, valid)
    detectors = {
        "silicon": CloseDetector(),
        "yunet": Detector("yunet", 320, 0.6),
        "yolo": Detector("yolo", 640, 0.25),
    }
    ref = {}
    with np.load(DATA / "references.npz") as f:
        for name in ("yunet", "yolo"):
            vectors = f[name]
            ref[name] = prototypes(
                vectors, e, np.linalg.norm(vectors, axis=1) > 0, lambda r: unit(r.mean(0))
            )

    def run(im, key):
        d = detectors["silicon" if key == "silicon_age" else key]
        row = primary(d(im), im.shape)
        if row is None:
            return False
        if key.startswith("silicon"):
            v, z = encoder(im, row)
            if key == "silicon_age":
                head.estimate(v, z)
            similarity = head.compare(head.descriptor(v), gallery)[0]
        else:
            similarity = ref[key] @ sface(im, row)
        similarity.argmax()
        return True

    names = ["silicon", "silicon_age", "yunet", "yolo"]
    result = timed([frames[i] for i in subset], {name: lambda im, n=name: run(im, n) for name in names})
    result.update(
        machine=platform.machine(), opencv=cv2.__version__, onnxruntime=ort.__version__, threads=1
    )
    (REPORTS / "silicon_identity_time.json").write_text(json.dumps(result, indent=2) + "\n")
    print(result, flush=True)


if __name__ == "__main__":
    verify()
    detector_timing()
    identity_timing()
