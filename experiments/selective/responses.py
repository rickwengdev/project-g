"""Extract unlabelled response probes before any new scoring. No evaluation panel import."""

import sys
from time import perf_counter
from zipfile import ZipFile

import numpy as np

from dataset import decode
from experiments.single.dataset import TRAIN, names

from .common import HERE, ROOT, digest
from .fields import generate
from .models import FILES, capture

COUNT = {"field": 384, "real": 320}
CACHE = ROOT / "responses"


def images(domain):
    if domain == "field":
        for i in range(COUNT[domain]):
            yield str(i), generate(i)
    elif domain == "real":
        with ZipFile(TRAIN) as z:
            for key in names("fit")[: COUNT[domain]]:
                yield key, decode(z.read("WIDER_train/images/" + key))
    else:
        raise ValueError("Unknown calibration domain")


def token(k, domain):
    return (
        digest(FILES[k])
        + " "
        + domain
        + " "
        + digest(HERE / "fields.py")
        + " "
        + digest(HERE / "models.py")
        + " "
        + digest(HERE / "responses.py")
    )


def result(k, domain):
    return CACHE / f"{k}_{domain}.npz"


def verify(k, domain):
    p = result(k, domain)
    stamp = p.with_suffix(".ok")
    if not stamp.exists():
        return False
    if stamp.read_text() != token(k, domain) + " " + digest(p):
        raise ValueError("Stale probes")
    return True


def load(k, domain):
    if not verify(k, domain):
        raise ValueError(k)
    with np.load(result(k, domain)) as f:
        ids = f["names"].tolist()
        raw = np.split(f["raw"], np.cumsum(f["counts"])[:-1])
        return dict(zip(ids, raw, strict=True))


def run(keys):
    CACHE.mkdir(exist_ok=True)
    for domain in COUNT:
        todo = [k for k in keys if not verify(k, domain)]
        if not todo:
            continue
        batch = list(images(domain))
        for k in todo:
            net = capture(k)
            start = perf_counter()
            raw = []
            for key, img in batch:
                x = net(img)
                if x.dtype != np.float32 or not np.isfinite(x).all():
                    raise ValueError("Bad response")
                raw.append(x)
            p = result(k, domain)
            with p.with_suffix(".tmp").open("wb") as z:
                np.savez(
                    z,
                    raw=np.concatenate(raw),
                    counts=list(map(len, raw)),
                    names=[n for n, _ in batch],
                )
            p.with_suffix(".tmp").replace(p)
            p.with_suffix(".ok").write_text(token(k, domain) + " " + digest(p))
            print(
                domain,
                k,
                len(raw),
                sum(map(len, raw)),
                round(perf_counter() - start, 1),
                flush=True,
            )
            del net, raw
        del batch


if __name__ == "__main__":
    first = [
        "y5s",
        "y7s",
        "yolo11s",
        "yolo12s",
        "yolo8n",
        "scrfd10",
        "yunet",
        "retina50",
    ]
    run(sys.argv[1:] or first + sorted(set(FILES) - set(first)))
