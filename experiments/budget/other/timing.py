"""Alternating order on the same development images to reduce thermal and load drift."""

import argparse
import json
from time import perf_counter
from zipfile import ZipFile

import numpy as np

from dataset import decode

from .capture import members
from .detector import OUT, Detector


def run(coreml):
    name = json.loads((OUT / "frozen.json").read_text())["selection"].split("_")[0]
    models = [Detector(coreml=coreml, model=m) for m in (name, "candidate")]
    src, files = members("wider", "dev", 144)
    times = np.zeros((len(files), 2))
    with ZipFile(src) as archive:
        for i, member in enumerate(files.values()):
            img = decode(archive.read(member))
            for j in (0, 1) if i % 2 == 0 else (1, 0):
                start = perf_counter()
                models[j](img)
                times[i, j] = (perf_counter() - start) * 1e3
    times = times[16:]
    row = {
        "n": len(times),
        "warmup": 16,
        "coreml": coreml,
        "order": "AB,BA alternating",
        "stock": name,
        "median_ms": np.median(times, axis=0).tolist(),
        "p95_ms": np.percentile(times, 95, axis=0).tolist(),
        "paired_median_delta_ms": float(np.median(times[:, 1] - times[:, 0])),
    }
    print(row)
    (OUT / "timing.json").write_text(json.dumps(row, indent=2) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--coreml", action="store_true")
    run(parser.parse_args().coreml)
