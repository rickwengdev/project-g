"""Add missing diagnostic logits to sparse DFL ablations without touching any predictions.

The locked runner stored six-column, decoded DFL predictions for deployment (the
other families already expose their internal coordinates). Replay of an
*ablation* also needs 64 pre-softmax values. Request them on a separate
graph, retain the true original as the only primary/deployment estimator,
and keep the auxiliary candidate list separate from the direct graph.
"""

import sys
from time import sleep

import numpy as np

from .. import models
from ..common import HERE, digest, save
from ..transport import law
from . import panels, run

REPORT = run.REPORT / "diagnostic"
WORK = run.WORK / "diagnostic"
DFL = {k for k in models.FILES if law.kind(k) == "dfl"}


def path(k, s):
    if k not in DFL:
        raise ValueError(k)
    return WORK / f"{k}_{s}.npz"


def token(k, s):
    return digest(HERE / "reserve/diagnostic.py") + digest(run.file(k, s))


def gather(k, s, e, net):
    raw, _, _ = run.predictions(k, s, e)
    x = []
    counts = []
    diff = np.zeros(2)
    ids = []
    mismatches = []
    for i, (name, image) in enumerate(panels.images(s)):
        y = net(image)
        a = raw[name]
        if y.shape[1] != 71 or a.shape[1] != 6 or not np.isfinite(y).all():
            raise ValueError("Unexpected diagnostic shapes")
        if len(a) != len(y) or not np.array_equal(a[:, 5], y[:, 5]):
            mismatches.append(i)
        elif len(y):
            error = abs(a - y[:, :6])
            diff = np.maximum(diff, [error[:, :4].max(), error[:, 4].max()])
        x.append(y)
        ids.append(name)
        counts.append(len(y))
    report = {
        "weight": k,
        "panel": s,
        "frames": len(ids),
        "rows": sum(counts),
        "different_membership_frames": len(mismatches),
        "row_aligned_max_px": float(diff[0]),
        "row_aligned_max_score": float(diff[1]),
        "locked": digest(panels.GATE),
        "source": digest(run.file(k, s)),
        "code": digest(HERE / "reserve/diagnostic.py"),
        "probe": "Separate auxiliary raw head tap on the same detector",
    }
    print(k, s, report["rows"], len(mismatches), diff, flush=True)
    if len(mismatches) > len(ids) * 0.04 or diff[1] > 0.1:
        raise ValueError("Incompatible probe output")
    f = path(k, s)
    run.store(f, {"keys": ids, "raw": np.concatenate(x), "counts": counts}, token(k, s))
    save(REPORT / f"{k}_{s}.json", {**report, "diagnostic": digest(f)})


def read(k, s):
    f = path(k, s)
    if not run.complete(f, token(k, s)):
        raise FileNotFoundError(f)
    with np.load(f, allow_pickle=False) as z:
        ids = z["keys"].tolist()
        if set(ids) != set(panels.table(s)):
            raise ValueError("Probe ID mismatch")
        return dict(
            zip(ids, np.split(z["raw"], z["counts"][:-1].cumsum()), strict=True)
        )


def main(wait):
    data = run.opened()
    todo = {(k, s) for k in DFL for s in panels.SPLITS}
    net = None
    last = None
    while todo:
        ready = [(k, s) for k, s in sorted(todo) if run.complete(run.file(k, s))]
        if not ready:
            if not wait:
                return
            sleep(12)
            continue
        for k, s in ready:
            if not run.complete(path(k, s), token(k, s)):
                if k != last:
                    if last is not None:
                        del net
                    net = models.capture(k)
                    last = k
                gather(k, s, data["models"][k], net)
            todo.remove((k, s))


if __name__ == "__main__":
    main("--wait" in sys.argv)
