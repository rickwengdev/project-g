"""Time WIDER detectors sequentially at the calibrated operating points."""

import json
import time
from zipfile import ZipFile

from dataset import SEED, decode
from engine import DATA, REPORTS, Crowd, Detector, np
from wider import ground_truth


def bench():
    report = json.loads((REPORTS / "detection.json").read_text())
    holdout = np.random.default_rng(SEED).permutation(list(ground_truth()))[
        report["calibration_images"] :
    ]
    rng = np.random.default_rng(SEED + 10)
    names = rng.choice(holdout, 170, replace=False)
    models = {}
    for key in ("int8", "scrfd", "yunet", "yolo", "crowd"):
        t = float(np.nextafter(np.float32(report[key]["threshold"]), np.float32(0)))
        models[key] = Crowd(t) if key == "crowd" else Detector(key, 640, t)
    timing = {key: [] for key in models}
    with ZipFile(DATA / "val.zip") as archive:
        for n in names:
            frame = decode(archive.read("WIDER_val/images/" + n))
            for key in rng.permutation(list(models)):
                start = time.perf_counter_ns()
                models[key](frame)
                timing[key].append((time.perf_counter_ns() - start) / 1e6)
    result = {"n": 160, "warmup": 10, "threads": 1}
    for key, values in timing.items():
        ms = values[10:]
        result[key] = {"median_ms": float(np.median(ms)), "p95_ms": float(np.percentile(ms, 95))}
    (REPORTS / "detector_latency.json").write_text(json.dumps(result, indent=2) + "\n")
    print(result)


if __name__ == "__main__":
    bench()
