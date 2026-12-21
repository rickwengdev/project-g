"""Acquire only missing training predictions for the two older public SCRFD interventions."""

import sys
from time import perf_counter
from zipfile import ZipFile

import numpy as np

from dataset import decode
from experiments.direction import infer as first
from experiments.robust import infer as second
from experiments.selective import responses
from experiments.single.dataset import VAL

from ...common import BASE, digest, read, save
from .. import calibrate as cal

STUDIES = {
    "start": (first, "direction/start_val.npz"),
    "robust": (second, "robust/wider_robust.npz"),
}
WORK = cal.WORK / "residual"
REPORT = cal.REPORT / "residual"


def old_path(k):
    return BASE / "data" / STUDIES[k][1]


def origin(k):
    return {
        "collector": digest(__file__),
        "raw": digest(old_path(k)),
        "network": digest(STUDIES[k][0].ROOT / (k + ".onnx")),
    }


def fetch(k):
    dest = WORK / (k + ".npz")
    note = REPORT / (k + ".json")
    if note.exists():
        info = read(note)
        if info["source"] != origin(k) or info["train"] != digest(dest):
            raise ValueError("Other predictions")
        return
    net = STUDIES[k][0].model(k, True)

    def infer(image):
        pred = net(image)
        return pred[:, [0, 1, 2, 3, -1]].copy()

    result = {}
    start = perf_counter()
    for name, im in responses.images("real"):
        result[name] = infer(im)
    if len(result) != 320:
        raise ArithmeticError("Incomplete footprint")
    peak = np.zeros(5)
    with ZipFile(VAL) as z, np.load(old_path(k), allow_pickle=False) as held:
        for tag in held.files[:6]:
            ref = held[tag]
            current = infer(decode(z.read("WIDER_val/images/" + tag)))
            if current.shape != ref.shape:
                raise ValueError("Stored candidate membership differs")
            peak = np.maximum(peak, abs(ref - current).max(0, initial=0.0))
        if max(peak[:4]) > 0.02 or peak[-1] > 0.00002:
            raise ValueError("Stored prediction mismatch")
    WORK.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(dest, **result)
    save(
        note,
        {
            "source": origin(k),
            "train": digest(dest),
            "frames": len(result),
            "old_alignment": peak.tolist(),
        },
        once=True,
    )
    print(
        "verified", k, len(result), peak, round(perf_counter() - start, 2), flush=True
    )


if __name__ == "__main__":
    if sys.argv[1] not in STUDIES:
        raise ValueError("Unrecognized detector")
    fetch(sys.argv[1])
