"""Reconstruct the frozen ONNX from the pinned original and 192 learned constants."""

import hashlib
import json

import numpy as np

from .detector import OUT, ROOT, digest
from .fit import fold


def restore():
    meta = json.loads((OUT / "frozen.json").read_text())
    delta = json.loads((OUT / "correction.json").read_text())
    op = np.zeros((3, 64, 65), "d")
    op[:, :, -1] = np.asarray(delta["bias_delta"]).reshape(3, 64)
    raw = fold(delta["model"], op).SerializeToString()
    expected = meta["budget"]["sha256"]
    if hashlib.sha256(raw).hexdigest() != expected:
        raise ValueError("Reconstructed model differs from the freeze")
    file = ROOT / "candidate.onnx"
    if not file.exists():
        with file.open("xb") as f:
            f.write(raw)
    if digest(file) != expected:
        raise ValueError("Refusing to replace existing mismatched weights")
    print(file, expected)


if __name__ == "__main__":
    restore()
