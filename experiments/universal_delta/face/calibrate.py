"""Use identical unlabelled correspondences for reference deletion scenarios."""

from functools import lru_cache
from io import BytesIO
from zipfile import ZipFile

import numpy as np
from PIL import Image

from experiments.selective import models, peers
from experiments.selective.delta import fit as old
from experiments.selective.explore import transfer
from experiments.single.dataset import TRAIN, names

from .. import solver
from ..common import DATA, HERE, OUT, digest, read

PLAN = HERE / "face/plan.json"
REPORT = OUT / "face"
WORK = DATA / "face"
KEYS = tuple(sorted(set(models.FILES) - {"y5p"}))
ARMS = (
    "base",
    "half",
    "relative",
    "corrected",
    "direct160four",
    "constant4",
    "affine4",
    "mean4",
    "worst4",
    "worst_affine",
    "worst_size",
    "canvas4",
    "folded",
)
LOCK = REPORT / "head_lock.json"


@lru_cache(maxsize=1)
def ratios():
    inputs = names("fit")[160:320]
    with ZipFile(TRAIN) as z:
        sizes = [
            Image.open(BytesIO(z.read("WIDER_train/images/" + n))).size for n in inputs
        ]
    return dict(zip(inputs, (640.0 / max(s) for s in sizes), strict=True))


@lru_cache(maxsize=1)
def evidence():
    return read(old.RULES), read(transfer.REPORT / "rules.json")


def projected(k):
    previous, baseline = evidence()
    prior = previous["models"][k]
    if prior["weight"] != digest(models.FILES[k]):
        raise ValueError(k)
    teachers = {m: np.array(previous["teachers"][m]) for m in peers.peers(k)}
    frame, idx, v, refs = old.observations(k, teachers)
    if refs != prior["refs"] or models.family(k) in {models.family(a) for a in refs}:
        raise ValueError("Unexpected reference")
    nominal = np.median(v, axis=1)
    np.testing.assert_array_equal(nominal[0], prior["coeff"]["constant4_plain"][0])
    wh = list(transfer.detections(k))[160:]
    if wh != list(ratios()):
        raise ValueError("Incorrect calibration order")
    r = np.array([ratios()[key] for key in wh])
    in_canvas = v.copy()
    in_canvas[:, :, :2] *= r[frame][None, :, None]
    canvas = np.median(in_canvas, axis=1)

    def four(hypotheses):
        blocks = [solver.solve([[1.0]], hypotheses[:, a : a + 1]) for a in range(4)]
        return np.array([step.delta[0] for step in blocks]), [
            step.audit() for step in blocks
        ]

    out, proof = four(nominal)
    desired, canvas_proof = four(canvas)
    co = prior["coeff"]
    prev = baseline["models"][k]

    def table(t):
        return np.broadcast_to(t, (4, 4)).copy()

    actions = {
        "base": table(np.zeros(4)),
        "half": table([-0.5, 0.0, 0.0, 0.0]),
        "relative": table([*prev["relative"], 0.0, 0.0]),
        "corrected": table([*prev["corrected"], 0.0, 0.0]),
        "constant4": np.asarray(co["constant4_plain"]),
        "affine4": np.asarray(co["affine4"]),
        "mean4": table(nominal.mean(0)),
        "worst4": table(out),
        "canvas4": table(desired),
    }
    if prior["groups"] != [0, 1, 2, 3]:
        raise ValueError("Require fully supported fixed groups")
    targets = np.stack([np.median(v[:, idx == i, :], axis=1) for i in range(4)], axis=1)
    w = np.array(prior["counts"], float)
    w /= w.sum()
    design = old.design(prior["groups"])
    h = design.T @ (design * w[:, None])
    fits = [solver.solve(h, (targets[:, :, j] * w) @ design) for j in range(4)]
    actions["worst_affine"] = design @ np.column_stack([u.delta for u in fits])
    actions["worst_size"] = np.stack([four(q)[0] for q in targets.transpose(1, 0, 2)])
    # This arm is independent from every solver input and kept only as a comparator.
    supervised = old.teacher_bias(k, transfer.split_labels(0, 160))
    actions["direct160four"] = table(supervised)
    if set(actions) != set(ARMS) - {"folded"}:
        raise ValueError("Incomplete controls")
    return {
        "coeff": {m: t.tolist() for m, t in actions.items()},
        "canvas_scenarios": canvas.tolist(),
        "nominal": nominal.tolist(),
        "worst4_proof": proof,
        "canvas_proof": canvas_proof,
        "affine_proof": [x.audit() for x in fits],
        "refs": refs,
        "pairs": len(frame),
        "images": len(np.unique(frame)),
    }


def apply(entry, arm, rows, wh):
    if arm == "base":
        return rows
    t = np.array(entry["coeff"][arm], float)
    if arm == "canvas4":
        t[:, :2] *= max(wh) / 640.0
    return old.apply(rows, t)
