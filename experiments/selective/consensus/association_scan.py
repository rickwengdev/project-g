"""Cross-view overlap and resize controls restricted to public tuning images."""

import numpy as np

from .calibration_scan import value
from .compare import evaluate
from .dev import Public, reserve
from .improved import DEFAULTS, _invoke, library
from .public import OUT, load_rows, write


def run():
    library()
    data = {k: v for k, v in load_rows().items() if not reserve(k)}
    keys = list(data)
    cases = []
    for suppression in [0.3, 0.35, 0.40, 0.45, 0.50, 0.55]:
        for assignment in [0.30, 0.4, 0.5, 0.6]:
            cases.append((assignment, suppression, 1.0, 0.5))
    for warp in (0.0, 0.5, 1.0):
        for strength in (0.0, 0.5, 1.0):
            cases.append((0.42, 0.4, warp, strength))
    records = []
    for assignment, suppression, warp, strength in cases:
        p = DEFAULTS.copy()
        p[30:33] = [assignment, suppression, warp]
        p[27:29] *= strength
        arrays = [_invoke(*v, p, 0) for v in data.values()]
        ap = evaluate(Public(keys, [len(x) for x in arrays]), arrays)
        r = {
            "q": [assignment, suppression, warp, strength],
            "ap": ap.tolist(),
            "value": value(ap),
        }
        records.append(r)
        print(r["q"], np.round(ap, 4), round(r["value"], 3), flush=True)
    write(OUT / "association_search.json", records)


if __name__ == "__main__":
    run()
