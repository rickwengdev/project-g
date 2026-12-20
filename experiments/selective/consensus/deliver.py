"""Store the frozen full public-development output in the shared comparison format."""

import json

import numpy as np

from ..explore.compare import read, store
from .freeze import FREEZE, lock, sha
from .public import OUT, WORK, annotations, write
from .verification import predictions


def deliver():
    lock()
    destination = WORK / "quartet_consensus_v2.npz"
    source = dict(zip(annotations(), predictions("v2"), strict=True))
    store(destination, source)
    loaded = read(destination)
    if list(loaded) != list(source) or any(
        not np.array_equal(loaded[k], u)
        or u.ndim != 2
        or u.shape[1] != 5
        or u.dtype != np.float32
        for k, u in source.items()
    ):
        raise AssertionError("Round trip changed a prediction")
    receipt = {
        "scope": "Public WIDER validation only",
        "filename": destination.name,
        "sha256": sha(destination),
        "bytes": destination.stat().st_size,
        "images": len(loaded),
        "predictions": sum(map(len, loaded.values())),
        "frozen_sha256": sha(FREEZE),
        "metrics": json.loads((OUT / "v2_public.json").read_text())["metrics"],
    }
    write(OUT / "predictions.json", receipt)
    print(destination, receipt["sha256"], receipt["bytes"], receipt["predictions"])


if __name__ == "__main__":
    deliver()
