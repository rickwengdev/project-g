"""Latency after warm-up. Fixed CPU threads, batch one, same order-randomized probes."""

import json
import platform
import time

from baselines import SFace
from dataset import SEED, decode, images
from engine import (
    DATA,
    MODELS,
    REPORTS,
    Detector,
    Encoder,
    aligned,
    cv2,
    np,
    ort,
    primary,
    unit,
)
from model import Heads
from protocol import trials
from train import prototypes


def bench():
    rng = np.random.default_rng(SEED + 8)
    with np.load(DATA / "features_int8.npz") as f:
        ids, v, base = f["ids"], f["v"], f["base"]
    with np.load(DATA / "references.npz") as f:
        ref = {key: f[key] for key in ["yunet", "yolo"]}
    enrollment, probes, _ = list(trials(ids))[1]
    subset = rng.choice(probes, 160, replace=False)
    frames = {}
    wanted = set(subset)
    for i, (_, _, raw) in enumerate(images()):
        if i in wanted:
            frames[i] = decode(raw)
        if len(frames) == len(wanted):
            break
    heads, enc = Heads(), Encoder()
    gallery = prototypes(heads.descriptor(v), enrollment, np.isfinite(base))
    det, fp_det = Detector(), Detector("scrfd")
    fp_heads = Heads(MODELS / "project_g_fp32.npz")
    with np.load(DATA / "features_scrfd.npz") as f:
        fp_gallery = prototypes(fp_heads.descriptor(f["v"]), enrollment, np.isfinite(f["base"]))
    sface = SFace()
    others = {}
    for d in [Detector("yunet", 320, 0.6), Detector("yolo", 640, 0.25)]:
        vec = ref[d.name]
        others[d.name] = (
            d,
            prototypes(
                vec, enrollment, np.linalg.norm(vec, axis=1) > 0, lambda rows: unit(rows.mean(0))
            ),
        )

    def run(img, name):
        fp = "fp32" in name
        model = fp_heads if fp else heads
        detector = (fp_det if fp else det) if name.startswith("project_g") else others[name][0]
        face = primary(detector(img), img.shape)
        if face is None:
            return False
        if name.startswith("project_g"):
            if name.endswith("_age"):
                raw, z, age = enc(img, face)
                model.estimate(raw, z, age)
            else:
                blob = cv2.dnn.blobFromImage(
                    aligned(img, face), 1 / 127.5, mean=(127.5,) * 3, swapRB=True
                )
                raw = enc.id_net.run(blob)[0][0]
            sim = model.compare(model.descriptor(raw), fp_gallery if fp else gallery)[0]
        else:
            sim = others[name][1] @ sface(img, face)
        sim.argmax()
        return True

    names = ["project_g", "project_g_age", "project_g_fp32", "project_g_fp32_age", "yunet", "yolo"]
    timings = {k: [] for k in names}
    for i in list(subset[:10]) + list(subset):
        for key in rng.permutation(names):
            name = str(key)
            start = time.perf_counter_ns()
            success = run(frames[i], name)
            timings[name].append(((time.perf_counter_ns() - start) / 1e6, success))
    result = {
        "device": platform.machine(),
        "python": platform.python_version(),
        "cv2": cv2.__version__,
        "onnxruntime": ort.__version__,
        "threads": 1,
        "n": len(subset),
        "warmup": 10,
    }
    shared = np.all([np.array(times[10:])[:, 1].astype(bool) for times in timings.values()], axis=0)
    result["common_detections"] = int(shared.sum())
    for name, times in timings.items():
        ms, success = np.array(times[10:]).T
        result[name] = {
            "median_ms": float(np.median(ms)),
            "median_common_ms": float(np.median(ms[shared])),
            "p95_ms": float(np.percentile(ms, 95)),
            "mean_ms": float(ms.mean()),
            "throughput_per_sec": float(1000 / ms.mean()),
            "detected": int(success.sum()),
        }
    (REPORTS / "latency.json").write_text(json.dumps(result, indent=2) + "\n")
    print(result)


if __name__ == "__main__":
    bench()
