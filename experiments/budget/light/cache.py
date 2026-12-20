"""Build a sparse, source-checked panel entirely within the old fit/dev IDs."""

from itertools import islice
from pathlib import Path
from zipfile import ZipFile

import numpy as np

from dataset import decode
from experiments.frontier.assets import SPEC
from experiments.frontier.runtime import Session
from experiments.robust.data import sources
from experiments.single.cache import CHUNK, MIN_TRAIN, chunks, flatten, tensor
from experiments.single.head import CELLS

DATA = Path(__file__).resolve().parents[3] / "data/budget/light"
OUT = Path(__file__).resolve().parents[3] / "reports/budget/light"
KEY = "scrfd10"


def wider(part):
    for names, rois, offsets, raw, ids in islice(chunks(KEY, part), 1024 // CHUNK):
        for i, name in enumerate(names):
            sub = slice(offsets[i], offsets[i + 1])
            yield name, rois[i], raw[sub], ids[sub] if len(ids) else CELLS


def ufdd(part, net):
    path, images = sources("ufdd", part)
    with ZipFile(path) as z:
        for i, (name, key) in enumerate(images.items()):
            x, roi = tensor(decode(z.read(key)))
            if i % 256 == 0:
                print(part, i, flush=True)
            yield name, roi, flatten(net.run(x)), CELLS


def store(domain, part, stream):
    keys, params, vals, indices, offsets = [], [], [], [], [0]
    for name, roi, raw, ids in stream:
        if not np.isfinite(raw).all() or len(ids) != len(raw):
            raise ValueError("Invalid cell data")
        mask = raw[:, :2].max(1) > MIN_TRAIN
        keys.append(name)
        params.append(roi)
        vals.append(raw[mask])
        indices.append(ids[mask].astype(np.int16))
        offsets.append(offsets[-1] + mask.sum())
    assert keys == list(sources(domain, part)[1])
    np.savez(
        DATA / f"{domain}_{part}.npz",
        names=keys,
        params=params,
        raw=np.vstack(vals),
        ids=np.concatenate(indices),
        offsets=offsets,
        source=SPEC[KEY]["sha256"],
        minimum=MIN_TRAIN,
    )
    print(domain, part, len(keys), offsets[-1], flush=True)


def load(domain, part):
    if domain not in ("ufdd", "wider") or part not in ("fit", "dev"):
        raise ValueError("Development splits only")
    with np.load(DATA / f"{domain}_{part}.npz") as f:
        names = f["names"].tolist()
        if (
            names != list(sources(domain, part)[1])
            or f["source"].item() != SPEC[KEY]["sha256"]
            or f["minimum"].item() != MIN_TRAIN
        ):
            raise ValueError("Stale cache")
        params, raw, ids, offsets = (f[k] for k in ("params", "raw", "ids", "offsets"))
        for i, name in enumerate(names):
            sub = slice(offsets[i], offsets[i + 1])
            yield name, params[i], raw[sub], ids[sub]


if __name__ == "__main__":
    DATA.mkdir(parents=True, exist_ok=True)
    OUT.mkdir(parents=True, exist_ok=True)
    for split in ("fit", "dev"):
        store("wider", split, wider(split))
    net = Session(KEY, 640, True)
    for split in ("fit", "dev"):
        store("ufdd", split, ufdd(split, net))
