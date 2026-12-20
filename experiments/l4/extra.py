"""Independent supplementary domain. Reuse the sealed model list and metric."""

import json
from time import perf_counter

import numpy as np

from experiments.robust.data import digest

from . import novel
from .build import verify
from .capture import confirmed, dest
from .common import HERE, OUT, ZERO, finish, save
from .evaluate import score, summarize
from .registry import ADAPTERS, FILES, LOCK, path

ID = "fddb256"
BIND = OUT / "novel_lock.json"


def bind(state):
    plan = HERE / "extra_protocol.json"
    rows = list(novel.images())
    ids = [k for k, img in rows]
    if len(set(ids)) != len(rows) or len(rows) != 256:
        raise ValueError("Image count")
    import hashlib

    content = {
        "base_freeze": digest(LOCK),
        "rules": digest(plan),
        "loader": digest(HERE / "novel.py"),
        "script": digest(HERE / "extra.py"),
        "ids_and_decoded_sha256": {
            k: hashlib.sha256(img.tobytes()).hexdigest() for k, img in rows
        },
    }
    if BIND.exists():
        if json.loads(BIND.read_text()) != content:
            raise ValueError("Supplement data changed")
    else:
        if any(dest(k, ID).exists() for k in state["models"]):
            raise ValueError("Predictions exist without manifest")
        save(BIND, content)
    return rows


def capture(k, entry, rows):
    if confirmed(k, ID):
        return
    if (
        digest(FILES[k]) != entry["before"]["sha256"]
        or digest(path(k)) != entry["after"]["sha256"]
    ):
        raise ValueError(k)
    a = ADAPTERS[k]
    base = a.capture(k, True)
    actual = a.capture(k, True, path(k))
    sparse, compiled, counts = [], [], []
    for key, im in rows:
        x = base(im)
        y = a.replay(k, actual(im), ZERO)
        sparse.append(x)
        compiled.append(finish(y)[:, :5])
        counts.append([len(x), len(compiled[-1]), len(y)])
    f = dest(k, ID)
    with f.with_suffix(".tmp").open("wb") as z:
        np.savez(
            z,
            names=[k for k, img in rows],
            raw=np.concatenate(sparse),
            pred=np.concatenate(compiled),
            counts=counts,
        )
    f.with_suffix(".tmp").replace(f)
    f.with_suffix(".ok").write_text(digest(LOCK) + " " + digest(f))


def main():
    state = verify()
    rows = bind(state)
    start = perf_counter()
    for k in sorted(FILES, key=lambda k: state["models"][k]["before"]["total_mac"]):
        capture(k, state["models"][k], rows)
        print(k, "done", round(perf_counter() - start, 1), flush=True)
    # The full set of outputs is collected before scoring.
    gt = novel.ground_truth()
    results = {}
    arrays = {}
    for k in sorted(FILES):
        results[k], arrays[k] = score(k, ID, gt, state["models"][k])
    report = summarize(ID, results, arrays)
    report.update(
        freeze=digest(BIND),
        images=len(gt),
        faces=int(sum(v.sum() for b, v in gt.values())),
    )
    save(OUT / "extra.json", report)


if __name__ == "__main__":
    main()
