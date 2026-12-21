"""Same images, classes, score ordering and weights on both sides of a comparison."""

from __future__ import annotations

import ctypes as ct
import io
import subprocess
import sys
from contextlib import redirect_stdout
from functools import lru_cache
from pathlib import Path

import numpy as np

from .sources import DATA, digest

SOURCE = Path(__file__).with_suffix(".cpp")
LEVELS = (0.5, 0.75)
GRID = np.linspace(0.0, 1.0, 101)


@lru_cache(maxsize=1)
def kernel():
    binary = DATA / ("metric_" + digest(SOURCE)[:16] + ".so")
    if not binary.exists():
        from tempfile import TemporaryDirectory

        with TemporaryDirectory(dir=DATA) as tmp:
            p = Path(tmp) / "module.so"
            subprocess.run(
                [
                    "c++",
                    "-O3",
                    "-std=c++17",
                    "-ffp-contract=off",
                    "-fPIC",
                    "-dynamiclib" if sys.platform == "darwin" else "-shared",
                    str(SOURCE),
                    "-o",
                    str(p),
                ],
                check=True,
            )
            p.replace(binary)
    lib = ct.CDLL(str(binary))
    I = ct.c_int

    def ptr(dtype):
        return np.ctypeslib.ndpointer(dtype=dtype, flags="C_CONTIGUOUS")

    V, F, B = ptr("i"), ptr("d"), ptr("b")
    lib.assign_boxes.argtypes = [I, I, I, V, V, F, F, ct.c_double, B]
    lib.integrate_ap.argtypes = [I, I, I, I, V, B, V, F, F, F]
    lib.assign_boxes.restype = lib.integrate_ap.restype = I
    return lib


def stack(rows):
    sizes = np.array([len(x) for x in rows], "i")
    ptr = np.cumsum([0, *sizes], dtype="i")
    a = np.ascontiguousarray(np.vstack(rows), dtype="d")
    if (
        a.shape != (int(ptr[-1]), 6)
        or not np.isfinite(a).all()
        or np.any(a[:, 2:4] <= 0)
    ):
        raise ValueError("Expected finite Nx6 rows of nondegenerate boxes")
    return ptr, a, np.repeat(np.arange(len(rows), dtype="i"), sizes)


def state(pred, gt, threshold):
    ds, p, _ = pred
    gs, g, _ = gt
    if ds.shape != gs.shape or threshold not in LEVELS:
        raise ValueError("Bad threshold or input alignment")
    out = np.zeros(len(p), dtype="b")
    code = kernel().assign_boxes(
        len(ds) - 1, len(p), len(g), ds, gs, p, g, threshold, out
    )
    if code:
        raise ArithmeticError(("assignment", code))
    return out


def category(n, didx, flags, gidx, weights):
    v = np.empty(len(weights), "d")
    if len(didx) != len(flags) or weights.ndim != 2 or weights.shape[1] != n:
        raise ValueError("Wrong dimensions")
    code = kernel().integrate_ap(
        n, len(flags), len(gidx), len(weights), didx, flags, gidx, GRID, weights, v
    )
    if code:
        raise ArithmeticError(("integral", code))
    return v


class Response:
    def __init__(self, rows, categories):
        self.n = len(rows)
        if any(len(x) > 100 or (np.diff(x[:, 4]) > 0).any() for x in rows):
            raise ValueError("Expected <=100 score-ordered predictions per image")
        self.p = stack(rows)
        _, p, _ = self.p
        self.ix = {}
        for cat in categories:
            h = np.flatnonzero(p[:, 5] == cat)
            self.ix[cat] = h[np.argsort(-p[h, 4], kind="stable")]

    def run(self, gt, w, categories, levels=LEVELS):
        out = np.zeros((len(levels), len(w), len(categories)))
        _, g, gi = gt
        status = [state(self.p, gt, t) for t in levels]
        for j, c in enumerate(categories):
            a = self.ix[c]
            b = gi[(g[:, 4] == c) & (g[:, 5] == 0)]
            if not len(b):
                raise ValueError(("Class with no positives", c))
            for t, flags in enumerate(status):
                out[t, :, j] = category(self.n, self.p[2][a], flags[a], b, w)
        return out


def official(pred, gt, cats):
    """Evaluate in the public API with precisely the same area, IoUs and subset."""
    import pycocotools.coco as api
    from pycocotools.cocoeval import COCOeval

    wanted = set(cats)
    imgs = [{"id": i + 1} for i in range(len(gt))]
    classes = [{"id": int(c), "name": str(c)} for c in cats]

    def wrap(rows, truth):
        record = api.COCO()
        terms = []
        for i, x in enumerate(rows):
            for line in x:
                a, b = map(int, line[4:]) if truth else (int(line[5]), 0)
                if a not in wanted:
                    continue
                z = {
                    "id": len(terms) + 1,
                    "image_id": i + 1,
                    "category_id": a,
                    "bbox": line[:4].tolist(),
                    "area": float(line[2] * line[3]),
                    "iscrowd": b,
                }
                if not truth:
                    z["score"] = float(line[4])
                terms.append(z)
        record.dataset = {"annotations": terms, "images": imgs, "categories": classes}
        record.createIndex()
        return record

    with redirect_stdout(io.StringIO()):
        check = COCOeval(wrap(gt, True), wrap(pred, False), "bbox")
        check.params.iouThrs = np.asarray(LEVELS)
        check.params.maxDets = [100]
        check.params.areaRng = [[0, 1.0e10]]
        check.params.areaRngLbl = ["all"]
        check.evaluate()
        check.accumulate()
        q = check.eval["precision"][:, :, :, 0, 0]
    if (q < 0).any():
        raise ValueError("Unmatched category support")
    return 100 * q.mean(axis=1)
