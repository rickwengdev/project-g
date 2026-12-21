"""Stage-independent WIDER development matches and verified frozen cutoffs."""

import hashlib
import json
import re
from pathlib import Path
from zipfile import ZipFile

import numpy as np

from experiments.frontier.wider_ap import annotations, flags
from experiments.selective.common import BASE, OUT, digest
from experiments.selective.exploratory_eval.matching import (
    Matches,
    Truth,
    ious,
    neighbors,
    thresholds,
)
from experiments.selective.exploratory_eval.wider import BANKS, verify_bank
from experiments.selective.explore import compare, warm

CUTS = OUT / "exploratory_eval/cutoffs.json"
REPORT = OUT / "examples"
PRIVATE = BASE / "output/selective/private"
METHODS = ("y7", "quartet_vote", "quartet_dynamic")
BUDGETS = ("0.01", "0.1", "1")
EVENTS = {0, 7, 18, 21, 28, 33, 34, 35, 36, 37, 38, 39, 40, 42, 43, 45, 46, 58}


def targets():
    return {k: (b, v[:, 2]) for k, (b, v) in annotations().items()}


def load(extra=()):
    source = json.loads(CUTS.read_text())
    gt = targets()
    if source["source_sha256"] != digest(CUTS.parent / source["source"]):
        raise ValueError("Changed reference study")
    study = json.loads((CUTS.parent / source["source"]).read_bytes())
    by_method = {}
    meta = {}
    cut = {}
    for method in METHODS:
        path = BANKS[method]
        if source["inputs"][method]["sha256"] != digest(path):
            raise ValueError("Changed development archive")
        p = warm.read(method) if method == "y7" else compare.read(path)
        verify_bank(p, gt)
        by_method[method] = p
        meta[method] = source["inputs"][method]
        cut[method] = source["cutoffs"][method]
        if any(
            cut[method][k] != study["methods"][method][k]["exclude_score_le"]
            for k in BUDGETS
        ):
            raise ValueError("Changed score threshold")
    for item in extra:
        label, eq, name = item.partition("=")
        if (
            not eq
            or not re.fullmatch("[a-zA-Z][a-zA-Z0-9_-]*", label)
            or label in by_method
        ):
            raise ValueError("Expected unique method=path.npz")
        path = Path(name).expanduser().resolve()
        if path.suffix != ".npz" or any(
            k in ("cohorts", "reserve", "finalset") for k in path.parts
        ):
            raise ValueError("Public WIDER development predictions only")
        with ZipFile(path) as z:
            if sum(f.file_size for f in z.infolist()) > 300_000_000:
                raise ValueError("Oversize prediction archive")
        with np.load(path, allow_pickle=False) as z:
            if set(z.files) == set(gt) and len(z.files) == len(gt):
                p = dict(z)
            else:
                if "pred" not in z or "counts" not in z:
                    raise ValueError("Expected keys, counts and pred")
                if "keys" in z:
                    ids = z["keys"].tolist()
                elif path.parent == warm.WORK.resolve() and path.name.startswith(
                    "warm_"
                ):
                    # Only the existing warm export uses implicit MAT-file order.
                    ids = list(gt)
                else:
                    raise ValueError("Use compare.store for explicit WIDER image IDs")
                counts = z["counts"]
                if (
                    len(ids) != len(gt)
                    or set(ids) != set(gt)
                    or counts.shape != (len(ids),)
                    or counts.dtype.kind not in "iu"
                    or (counts < 0).any()
                    or int(counts.sum()) != len(z["pred"])
                ):
                    raise ValueError("Broken archive alignment")
                p = compare.read(path)
        total = verify_bank(p, gt)
        m = Matches.create(Truth.create(gt, wider_protocol=True), p)
        limits = thresholds(
            m, np.ones((1, len(gt)), dtype="i8"), list(map(float, BUDGETS))
        )[0]
        cut[label] = {
            b: float(score) if np.isfinite(score) else None
            for b, score in zip(BUDGETS, limits, strict=True)
        }
        meta[label] = {"name": path.name, "sha256": digest(path), "n": total}
        by_method[label] = p
    return gt, by_method, cut, meta


def pair(p, b, v):
    """Independent, stable high-score first, single best GT with inclusive endpoints."""
    if not len(b) or len(p) == 0:
        raise ValueError("The gallery requires visible group frames")
    x = np.asarray(p, dtype="d")
    u = ious(x, b, True)
    j = u.argmax(1)
    best = u[np.arange(len(p)), j]
    status = np.zeros(len(p), dtype=np.int8)  # fp=0, tp=1, ignore=2
    passing = best >= 0.5
    status[passing & ~v[j]] = 2
    which = np.flatnonzero(passing & v[j])
    first = which[np.unique(j[which], return_index=True)[1]]
    status[first] = 1
    count, ok = flags(x, b, v[:, None], min_iou=0.5)
    if not np.array_equal(ok[:, 0], status == 1) or not np.array_equal(
        count[:, 0], status != 2
    ):
        raise ValueError("WIDER flag mismatch")
    match = np.full(len(b), -1, dtype=int)
    match[j[first]] = first
    return status, j, best, match


def selections(scores, cut):
    return np.ones(len(scores), bool) if cut is None else scores.astype("d") > cut


def evaluate_image(k, gt, all_pred, cut):
    b, v = gt[k]
    count = np.zeros(len(b), int)
    near, _ = neighbors(b[v], True)
    count[v] = near.sum(1)
    tiny = v & (b[:, 2:].min(1) < 16) & (b[:, 2:] > 0).all(1)
    values = {}
    for m, pred in all_pred.items():
        x = pred[k]
        if not len(x):
            s, j, ov, hit = (
                np.array([], int),
                np.array([], int),
                np.array([], float),
                np.full(len(b), -1, int),
            )
        else:
            s, j, ov, hit = pair(x, b, v)
        points = {}
        for budget in BUDGETS:
            keep = selections(x[:, 4], cut[m][budget])
            ok = np.zeros(len(b), bool)
            ok[j[keep & (s == 1)]] = True
            points[budget] = (
                ok,
                int(np.sum(keep & (s == 0))),
                int(np.sum(keep & (s == 2))),
            )
        values[m] = (x, s, j, ov, hit, points)
    return tiny, count, values


def sha(b):
    return hashlib.sha256(b).hexdigest()
