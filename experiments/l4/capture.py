"""Sealed data collection. Never loads evaluation labels. Direct deployment on every image."""

import sys
from time import perf_counter

import numpy as np

from experiments.robust.data import digest

from .build import verify
from .common import ROOT, ZERO, finish
from .panels import images
from .registry import ADAPTERS, FILES, LOCK, path


def dest(k, s):
    return ROOT / "cache" / f"{k}_{s}.npz"


def confirmed(k, s):
    p = dest(k, s)
    receipt = p.with_suffix(".ok")
    if not receipt.exists():
        return False
    if receipt.read_text() != digest(LOCK) + " " + digest(p):
        raise ValueError(f"Changed predictions {p.name}")
    return True


def collect(k, state, splits):
    a = ADAPTERS[k]
    ref = state["models"][k]
    if (
        digest(FILES[k]) != ref["before"]["sha256"]
        or digest(path(k)) != ref["after"]["sha256"]
    ):
        raise ValueError(k)
    todo = [s for s in splits if not confirmed(k, s)]
    if not todo:
        return
    base = a.capture(k, True)
    actual = a.capture(k, True, path(k))
    for s in todo:
        f = dest(k, s)
        f.parent.mkdir(parents=True, exist_ok=True)
        names = []
        sparse = []
        compiled = []
        counts = []
        start = perf_counter()
        for i, (key, image) in enumerate(images(s)):
            raw = base(image)
            moved = a.replay(k, actual(image), ZERO)
            sparse.append(raw)
            compiled.append(finish(moved)[:, :5])
            counts.append([len(raw), len(compiled[-1]), len(moved)])
            names.append(key)
            if i == 0 or i == 255:
                print(k, s, i + 1, round(perf_counter() - start, 2), flush=True)
        if len(names) != 512 or len(set(names)) != 512:
            raise ValueError(s)
        with f.with_suffix(".tmp").open("wb") as z:
            np.savez(
                z,
                names=names,
                raw=np.concatenate(sparse),
                pred=np.concatenate(compiled),
                counts=counts,
            )
        f.with_suffix(".tmp").replace(f)
        f.with_suffix(".ok").write_text(digest(LOCK) + " " + digest(f))
        print(k, s, "done", round(perf_counter() - start, 2), flush=True)


def load(k, s):
    if not confirmed(k, s):
        raise FileNotFoundError(dest(k, s))
    with np.load(dest(k, s)) as f:
        n = f["counts"]
        names = f["names"].tolist()
        raw = np.split(f["raw"], n[:-1, 0].cumsum())
        out = np.split(f["pred"], n[:-1, 1].cumsum())
        return (
            dict(zip(names, raw, strict=True)),
            dict(zip(names, out, strict=True)),
            int(n[:, 2].sum()),
        )


if __name__ == "__main__":
    state = verify()
    for k in sys.argv[1:] or sorted(
        FILES, key=lambda a: state["models"][a]["before"]["total_mac"]
    ):
        collect(k, state, ["ufdd", "oi"])
