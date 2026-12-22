"""Check the transfer protocol, then evaluate both fixed train panels without tuning."""

from __future__ import annotations

import sys

import numpy as np
import scipy

from ..sources import digest, read, seal
from . import acquire, measure, reader, stats
from .stats import HERE, REPORT, SOURCES, SPLITS

SEAL = REPORT / "scoring.json"


def spec():
    acquire.verify()
    inventory = read(reader.INVENTORY)
    if inventory["source"] != digest(acquire.INPUTS) or inventory["code"] != digest(
        reader.__file__
    ):
        raise ValueError("Input manifest mismatch")
    return {
        "code": {f: digest(HERE / f) for f in ("run.py", "reader.py")},
        "lock": digest(acquire.LOCK),
        "inventory": digest(reader.INVENTORY),
        "numpy": np.__version__,
        "scipy": scipy.__version__,
    }


def freeze():
    if SEAL.exists() or any((REPORT / (s + ".json")).exists() for s in SPLITS):
        raise FileExistsError("Late scoring lock")
    seal(SEAL, spec())


def run():
    if spec() != read(SEAL):
        raise ValueError("Changed implementation")
    inventory = read(reader.INVENTORY)
    tables = {k: reader.Table(k, inventory["sources"][k]) for k in SOURCES}
    panels = reader.splits(tables)
    split = acquire.DATA / "split.json"
    if digest(split) != inventory["split"] or panels != read(split):
        raise ValueError("Panel drift")
    observed = {}
    for s in SPLITS:
        path = REPORT / (s + ".json")
        if not path.exists():
            row = measure.run(tables, panels[s])
            seal(path, {"scoring": digest(SEAL), "panel": s, **row})
        current = read(path)
        if (
            current["scoring"] != digest(SEAL)
            or current["panel"] != s
            or current["images"] != len(panels[s])
        ):
            raise ValueError("Wrong evidence")
        observed[s] = current
    values = stats.results(observed, read(HERE / "plan.json"))
    seal(
        REPORT / "result.json",
        {
            "lock": digest(acquire.LOCK),
            "scoring": digest(SEAL),
            "inventory": digest(reader.INVENTORY),
            "summary": values,
            "evidence": {s: digest(REPORT / (s + ".json")) for s in SPLITS},
        },
    )
    stats.verify()


if __name__ == "__main__":
    if sys.argv[1] == "freeze":
        freeze()
    elif sys.argv[1] == "score":
        run()
    else:
        raise ValueError("Use freeze or score")
