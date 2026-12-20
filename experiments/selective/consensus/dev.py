"""Explore candidates on a deterministic subset of public validation only."""

import ctypes
import hashlib

import numpy as np

from .public import OUT, WORK, annotations, load_rows, warm, write

CACHE = WORK / "assigned.npz"
SPLIT = "WIDER-public-v2"
MODELS = ["y7", "high", "tiny", "wide"]


def reserve(key):
    return (
        int.from_bytes(hashlib.sha256((SPLIT + key).encode()).digest()[:4], "big") % 5
        == 0
    )


def bank():
    if not CACHE.exists():
        data = load_rows()
        arrays = []
        for items, w, h in data.values():
            c = warm.pool.collection(items, w, h)
            if c is None:
                arrays.append(np.zeros((0, 4, 8), dtype="f"))
                continue
            a, ix, take, group, sim, q, _trust, pixel = c
            part = np.zeros((len(ix), 4, 8), dtype="f")
            chosen = a[take]
            part[group, chosen[:, 6].astype(int)] = np.column_stack(
                [chosen[:, :5], sim, pixel[take], q[take]]
            )
            arrays.append(part)
        idx = np.cumsum([0, *map(len, arrays)])
        tmp = WORK / "assigned.pending"
        with tmp.open("wb") as fh:
            np.savez(fh, keys=list(data), idx=idx, values=np.concatenate(arrays))
        tmp.replace(CACHE)
    with np.load(CACHE, allow_pickle=False) as z:
        return z["keys"].tolist(), z["idx"], z["values"]


def pointer(x):
    return ctypes.c_void_p(x.ctypes.data)


class Public:
    def __init__(self, keys, counts):
        self.lib = ctypes.CDLL(str(WORK / "_dev_metrics.so"))
        self.lib.closest.restype = self.lib.metrics.restype = None
        self.keys = keys
        self.n = np.asarray(counts, np.int32)
        self.begin = np.cumsum([0, *self.n], dtype=np.int32)
        gt = annotations()
        self.boxes = np.ascontiguousarray(
            np.concatenate([gt[k][0] for k in keys]), dtype="d"
        )
        self.mask = np.ascontiguousarray(
            np.concatenate([gt[k][1] for k in keys]), dtype=np.uint8
        )
        self.offset = np.cumsum([0, *[len(gt[k][0]) for k in keys]], dtype=np.int32)

    def closest(self, x):
        obs = np.ascontiguousarray(x, dtype=np.float32)
        if obs.shape != (self.begin[-1], 4) or not np.isfinite(obs).all():
            raise ValueError("Invalid box buffer")
        i = np.empty(len(obs), dtype=np.int32)
        q = np.empty(len(obs), dtype="d")
        self.lib.closest(
            len(self.keys),
            pointer(self.begin),
            pointer(self.offset),
            pointer(obs),
            pointer(self.boxes),
            pointer(i),
            pointer(q),
        )
        return i, q

    def metrics(self, matched, p):
        i, q = matched
        score = np.ascontiguousarray(p, dtype=np.float32)
        if (
            i.dtype != np.int32
            or q.dtype != np.float64
            or not i.flags.c_contiguous
            or not q.flags.c_contiguous
            or not (i.shape == q.shape == score.shape == (self.begin[-1],))
            or not np.isfinite(score).all()
            or i.max() >= len(self.mask)
        ):
            raise ValueError("Invalid match buffer")
        result = np.empty(6, dtype="d")
        self.lib.metrics(
            len(i),
            len(self.mask),
            pointer(i),
            pointer(q),
            pointer(score),
            pointer(self.mask),
            pointer(result),
        )
        return result * 100


def train():
    keys, idx, values = bank()
    active = np.array([not reserve(k) for k in keys], bool)
    rows = values[np.repeat(active, np.diff(idx))]
    source = Public(
        [k for k, ok in zip(keys, active, strict=True) if ok], np.diff(idx)[active]
    )
    return source, rows


def inspect():
    e, v = train()
    print("Development", len(e.keys), "images", v.shape, flush=True)
    result = {}
    print(
        "Model / projected px / confidence > .45 / p50 / p75 / center / size biases / absolute center / logwidth deviations"
    )
    for j, name in enumerate(MODELS):
        d = v[:, j]
        i, q = e.closest(d[:, :4])
        ok = (i >= 0) & (e.mask[i, 2] > 0) & (q >= 0.50)
        gt = e.boxes[i]
        predicted = d[:, :4]
        shift = (
            gt[:, :2] - predicted[:, :2] + 0.5 * (gt[:, 2:] - predicted[:, 2:])
        ) / np.clip(predicted[:, 2:], 1e-6, None)
        scale = np.log(
            np.maximum(1e-6, gt[:, 2:]) / np.clip(predicted[:, 2:], 1e-6, None)
        )
        for lo, hi in [
            (0, 8),
            (8, 14),
            (14, 22),
            (22, 36),
            (36, 64),
            (64, 120),
            (120, 220),
            (220, 1e5),
        ]:
            take = (d[:, 6] >= lo) & (d[:, 6] < hi) & (d[:, 4] > 0.45)
            good = take & ok
            if good.sum() < 10:
                continue
            vals = np.column_stack([shift, scale])[good]
            print(
                name,
                lo,
                take.sum(),
                round(np.mean(q[take] >= 0.5), 3),
                round(np.mean(q[take] >= 0.75), 3),
                np.round(np.median(vals, 0) * 100, 2),
                np.round(np.median(abs(vals), 0) * 100, 2),
            )
        summary = []
        for lo, hi in zip(
            [0.05, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8],
            [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 1],
            strict=True,
        ):
            take = (d[:, 4] >= lo) & (d[:, 4] < hi)
            if not take.any():
                continue
            summary.append(
                {
                    "low": lo,
                    "n": int(take.sum()),
                    "rate50": float(np.mean(q[take] >= 0.5)),
                    "rate75": float(np.mean(q[take] >= 0.75)),
                }
            )
        result[name] = summary
        print(
            "p50 / p75",
            [(round(x["rate50"], 2), round(x["rate75"], 2)) for x in summary],
        )
    write(
        OUT / "development_diagnostics.json",
        {"images": len(e.keys), "split": SPLIT, "views": result},
    )


if __name__ == "__main__":
    inspect()
