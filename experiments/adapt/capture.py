"""Capture direct deployment on every blind image. No labels in the forward pass."""

import sys
from time import perf_counter

import numpy as np

from experiments.l4.common import ZERO, finish
from experiments.robust.data import digest

from .build import verify
from .core import DIRECT, FILES, LOCK, ROOT, capture, replay, target
from .panels import SPLITS, images


def dest(k, s):
    return ROOT / "cache" / f"{k}_{s}.npz"


def certified(k, s):
    f = dest(k, s)
    check = f.with_suffix(".ok")
    if not check.exists():
        return False
    if check.read_text() != digest(LOCK) + " " + digest(f):
        raise ValueError(f"Stale output {f.name}")
    return True


def collect(k, record):
    if digest(FILES[k]) != record["before"]["sha256"]:
        raise ValueError(k)
    todo = [s for s in SPLITS if not certified(k, s)]
    if not todo:
        return
    probe = capture(k)
    deployed = {}
    for a in DIRECT:
        f = target(k, a)
        if digest(f) != record[a]["cost"]["sha256"]:
            raise ValueError(a)
        deployed[a] = capture(k, True, f)
    for s in todo:
        start = perf_counter()
        names = []
        rows = {"raw": [], **{a: [] for a in DIRECT}}
        sizes = {a: [] for a in DIRECT}
        for i, (name, image) in enumerate(images(s)):
            names.append(name)
            rows["raw"].append(probe(image))
            for a in DIRECT:
                p = replay(k, deployed[a](image), ZERO)
                sizes[a].append(len(p))
                rows[a].append(finish(p)[:, :5])
        if len(names) != 256 or len(set(names)) != 256:
            raise ValueError("Incomplete capture")
        result = {"names": names}
        for v, batch in rows.items():
            result[v] = np.concatenate(batch)
            result[v + "_n"] = list(map(len, batch))
        for a, n in sizes.items():
            result[a + "_pre"] = n
        f = dest(k, s)
        f.parent.mkdir(exist_ok=True)
        with f.with_suffix(".tmp").open("wb") as tmp:
            np.savez(tmp, **result)
        f.with_suffix(".tmp").replace(f)
        f.with_suffix(".ok").write_text(digest(LOCK) + " " + digest(f))
        print("done", k, s, len(names), round(perf_counter() - start, 2), flush=True)


def load(k, s):
    if not certified(k, s):
        raise FileNotFoundError(dest(k, s))
    with np.load(dest(k, s), allow_pickle=False) as f:
        ids = f["names"].tolist()

        def unpack(label):
            return dict(
                zip(ids, np.split(f[label], f[label + "_n"][:-1].cumsum()), strict=True)
            )

        return (
            unpack("raw"),
            {a: unpack(a) for a in DIRECT},
            {a: int(f[a + "_pre"].sum()) for a in DIRECT},
        )


if __name__ == "__main__":
    state = verify()
    keys = sys.argv[1:] or sorted(
        FILES, key=lambda k: state["models"][k]["before"]["total_mac"]
    )
    for k in keys:
        collect(k, state["models"][k])
