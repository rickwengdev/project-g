"""One loader for the 79 series tasks. Development and confirmation sets are fixed by origin."""

from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[3]
FOLDERS = {
    "phase2": ROOT / "data/phase2",
    "new": ROOT / "data/universal_delta/new_series",
    "unseen": ROOT / "data/universal_delta/unseen",
}
WHERE = {p.stem: (k, p) for k, d in FOLDERS.items() for p in sorted(d.glob("*.npz"))}
DEV = tuple(k for k, (f, _) in WHERE.items() if f == "phase2")
CONFIRM = tuple(k for k, (f, _) in WHERE.items() if f != "phase2")


def load(name):
    """x, y, xt, yt with x of shape (cases, length, channels), scaled with training statistics."""
    with np.load(WHERE[name][1], allow_pickle=False) as z:
        return z["x"], z["y"].astype("i8"), z["xt"], z["yt"].astype("i8")


def chance(y, yt):
    return 100 * float(np.bincount(yt, minlength=y.max() + 1).max() / len(yt))


if __name__ == "__main__":
    assert len(WHERE) == 79 and len(DEV) == 35 and len(CONFIRM) == 44
    for group in (DEV, CONFIRM):
        rows = [load(k) for k in group]
        for x, y, xt, yt in rows:
            assert x.ndim == 3 and np.isfinite(x).all() and np.isfinite(xt).all()
            assert len(x) == len(y) and len(xt) == len(yt) and set(yt) <= set(y)
        print(len(group), "tasks", "train cases", sum(len(r[1]) for r in rows), "test cases",
              sum(len(r[3]) for r in rows), "median train", int(np.median([len(r[1]) for r in rows])),
              "median test", int(np.median([len(r[3]) for r in rows])),
              "multichannel", sum(r[0].shape[2] > 1 for r in rows))
