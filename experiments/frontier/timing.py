"""Steady-state deployment costs on the same decoded frames; no other benchmarks running."""

import json
from time import perf_counter_ns
from zipfile import ZipFile

import numpy as np

from dataset import SEED, decode, images
from engine import DATA, aligned, cv2, primary, unit
from protocol import trials
from silicon import CloseDetector, SiliconHeads, SymmetricEncoder
from train import prototypes

from .assets import LOCAL, OUT
from .collect import Detector
from .external import ArcEncoder
from .identity import combine, uncertain
from .pyramid import MODES, vote
from .wider_ap import annotations


def stats(vals):
    return {
        "n": len(vals),
        "mean_ms": float(np.mean(vals)),
        "p50_ms": float(np.median(vals)),
        "p95_ms": float(np.percentile(vals, 95)),
    }


def detector_times():
    sizes = [
        "scrfd05_640",
        "scrfd25_640",
        "scrfd10_640",
        "scrfd34_640",
        "retina50_640",
        "scrfd10_1280",
        "scrfd05_1920",
    ]
    rng = np.random.default_rng(SEED + 87)
    names = rng.choice(list(annotations()), 96, replace=False)
    with ZipFile(DATA / "val.zip") as z:
        frames = [decode(z.read("WIDER_val/images/" + n)) for n in names]
    # Isolate memory use. Model loading, compilation and warm-up excluded.
    result = {}
    for key in sizes + ["large_pair", "two_scales", "precision", "equal_size", "ensemble"]:
        streams = []
        for k in MODES.get(key, (key,)):
            name, size = k.split("_")
            streams.append(Detector(name, int(size), True))
        times = []
        for img in frames[:6] + frames:
            start = perf_counter_ns()
            if len(streams) == 1:
                rows = streams[0](img)
            else:
                rows = vote([net(img) for net in streams])
            times.append((perf_counter_ns() - start) / 1e6)
            if not np.isfinite(rows).all():
                raise ValueError(key)
        result[key] = stats(times[6:])
        print(key, result[key], flush=True)
        del streams
    return result


def recognition_times():
    with np.load(DATA / "portraits.npz") as f:
        ids = f["ids"]
    e, q, labels = list(trials(ids))[1]
    rng = np.random.default_rng(SEED + 43)
    cases = np.r_[
        rng.choice(np.flatnonzero(labels >= 0), 96, replace=False),
        rng.choice(np.flatnonzero(labels < 0), 48, replace=False),
    ]
    rng.shuffle(cases)
    subset = set(q[cases])
    frames = {i: decode(raw) for i, (_, _, raw) in enumerate(images()) if i in subset}
    det = CloseDetector()
    native = SymmetricEncoder()
    heads = SiliconHeads()
    nets = {k: ArcEncoder(k, True) for k in ("r50", "r100")}
    with np.load(DATA / "silicon.npz") as f:
        gallery = prototypes(heads.descriptor(f["v"]), e, f["valid"])
    refs = {}
    for name in nets:
        with np.load(LOCAL / f"age_{name}.npz") as f:
            for kind in ("raw", "flip"):
                ref = unit(f[kind][np.searchsorted(f["ix"], e)])
                refs[name + "_" + kind] = unit(ref.mean(1))

    def run(img, key):
        face = primary(det(img), img.shape)
        if face is None:
            return False, False
        if key in ("native", "cascade", "cascade_single", "always_fused"):
            v, _z = native(img, face)
            s = heads.compare(heads.descriptor(v), gallery)[0]
            if key == "native" or (key in ("cascade", "cascade_single") and not uncertain(s)[0]):
                s.argmax()
                return True, False
            mode = "r100_raw" if key == "cascade_single" else "r100_flip"
        else:
            mode = key
        crop = aligned(img, face)
        net = nets[mode.split("_")[0]]
        big = net(crop)
        if mode.endswith("_flip"):
            big = (big + net(cv2.flip(crop, 1))) * 0.5
        sim = refs[mode] @ unit(big)
        if key in ("cascade", "cascade_single", "always_fused"):
            sim = combine(s, sim)
        sim.argmax()
        return True, True

    methods = ["native", "cascade_single", "cascade", "r100_raw", "r100_flip", "r50_raw", "always_fused"]
    records = {k: [] for k in methods}
    for i, j in enumerate([*cases[:6], *cases]):
        frame = frames[q[j]]
        for name in rng.permutation(methods):
            start = perf_counter_ns()
            ok, heavy = run(frame, name)
            elapsed = (perf_counter_ns() - start) / 1e6
            if i >= 6:
                if not ok:
                    raise ValueError("Unsupported comparison on a missed face")
                records[name].append((elapsed, labels[j] >= 0, heavy))
    return {
        k: {
            "all": stats([v for v, _, _ in rows]),
            "known": stats([v for v, t, _ in rows if t]),
            "unknown": stats([v for v, t, _ in rows if not t]),
            "reruns": sum(int(heavy) for _, _, heavy in rows),
        }
        for k, rows in records.items()
    }


def age_times():
    from .age_fusion import AgeFusion
    from .cascade import CascadeHeads

    heads = CascadeHeads(True)
    detector = CloseDetector()
    encoder = SymmetricEncoder()
    extra = AgeFusion(heads, True)
    with np.load(DATA / "portraits.npz") as f:
        ids = f["ids"]
    q = list(trials(ids))[1][1]
    chosen = set(np.random.default_rng(843).choice(q, 54, replace=False))
    frames = [decode(raw) for i, (_, _, raw) in enumerate(images()) if i in chosen]
    items = {"native": [], "fusion": [], "mivolo": []}
    from .face_cache import crop_face

    rng = np.random.default_rng(42)
    for i, im in enumerate(frames):
        for key in rng.permutation(list(items)):
            t = perf_counter_ns()
            face = primary(detector(im), im.shape)
            if face is None:
                raise ValueError("Missed face in paired age timing")
            if key == "mivolo":
                value = extra.model(crop_face(im, face))
            else:
                value = heads.estimate(*encoder(im, face))
                if key == "fusion":
                    value = extra(im, face, value)
            elapsed = (perf_counter_ns() - t) / 1e6
            if not np.isfinite(value):
                raise ValueError("Nonfinite age")
            if i >= 6:
                items[key].append(elapsed)
    return {name: stats(times) for name, times in items.items()}


if __name__ == "__main__":
    import sys

    if "--identity-only" in sys.argv:
        report = json.loads((OUT / "timing.json").read_text())
        report["identity"] = recognition_times()
        (OUT / "timing.json").write_text(json.dumps(report, indent=2) + "\n")
        sys.exit(0)
    summary = {
        "backend": "ORT CoreML ALL with CPU fallback, native CPU MBF",
        "warmup": 6,
        "identity": recognition_times(),
        "age": age_times(),
        "detection": detector_times(),
    }
    (OUT / "timing.json").write_text(json.dumps(summary, indent=2) + "\n")
