"""Capture complete primary predictions. All accepted graphs run independently."""

import sys
from time import perf_counter

import numpy as np

from experiments.l4.common import ZERO, finish

from .build import selected, verify
from .cohorts import panels
from .common import ROOT, digest
from .decision import LOCK, METHODS
from .models import FILES, capture, replay


def dest(k, s):
    return ROOT / "heldout" / f"{k}_{s}.npz"


def exists(k, s):
    file = dest(k, s)
    rec = file.with_suffix(".ok")
    if not rec.exists():
        return False
    if rec.read_text() != digest(LOCK) + " " + digest(file):
        raise ValueError("Stale prediction receipt")
    return True


def read(k, s):
    if not exists(k, s):
        raise FileNotFoundError(dest(k, s))
    with np.load(dest(k, s), allow_pickle=False) as z:
        names = z["keys"].tolist()

        def get(a):
            return dict(
                zip(names, np.split(z[a], z[a + "_n"][:-1].cumsum()), strict=True)
            )

        return (
            get("raw"),
            {a: get(a) for a in ["base", *METHODS]},
            {a: int(z[a + "_pre"].sum()) for a in ["base", *METHODS]},
        )


def collect(k, entry):
    todo = [s for s in panels.SPLITS if not exists(k, s)]
    if not todo:
        return
    if digest(FILES[k]) != entry["before"]["sha256"]:
        raise ValueError(k)
    print("start", k, flush=True)
    networks = {}
    originals = capture(k)
    for kind in METHODS:
        graph = selected(k, kind, entry)
        if digest(graph) != entry[kind]["cost"]["sha256"]:
            raise ValueError((kind, k))
        if not entry[kind]["abstain"]:
            networks[kind] = capture(k, graph)
    for s in todo:
        start = perf_counter()
        raw = []
        keys = []
        rows = {a: [] for a in ["base", *METHODS]}
        pre = {a: [] for a in rows}
        for name, im in panels.images(s):
            keys.append(name)
            x = originals(im)
            raw.append(x)
            for a, v in rows.items():
                if a != "base" and a not in networks:
                    v.append(rows["base"][-1])
                    pre[a].append(pre["base"][-1])
                    continue
                r = x if a == "base" else networks[a](im)
                head = replay(k, r, ZERO)
                v.append(finish(head)[:, :5])
                pre[a].append(len(head))
        if len(set(keys)) != len(keys) or set(keys) != set(panels.table(s)):
            raise ValueError("Incomplete panel")
        out = {"keys": keys, "raw": np.concatenate(raw), "raw_n": list(map(len, raw))}
        for a, t in rows.items():
            out[a] = np.concatenate(t)
            out[a + "_n"] = list(map(len, t))
            out[a + "_pre"] = pre[a]
        p = dest(k, s)
        p.parent.mkdir(exist_ok=True)
        with p.with_suffix(".tmp").open("wb") as f:
            np.savez(f, **out)
        p.with_suffix(".tmp").replace(p)
        p.with_suffix(".ok").write_text(digest(LOCK) + " " + digest(p))
        print("captured", k, s, len(keys), round(perf_counter() - start, 2), flush=True)


if __name__ == "__main__":
    state = verify()
    order = sorted(FILES, key=lambda k: state["models"][k]["before"]["total_mac"])
    for k in sys.argv[1:] or order:
        collect(k, state["models"][k])
