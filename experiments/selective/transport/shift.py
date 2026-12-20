"""Self-response acquisition. Inputs are fixed unlabelled stimuli only.

Record matching pairs and the original unmodified logits. Do not store crops
or landmark metadata and do not call another detection model to form targets.
"""

import sys
from time import perf_counter

import numpy as np
from scipy.special import expit

from engine import letterbox
from experiments.l4.common import ZERO, finish

from .. import models, responses, target
from ..common import HERE, OUT, ROOT, digest
from ..peers import mutual

LOCATION = ROOT / "transport"
REPORT = OUT / "transport"
FILES = {**models.FILES, "yv2": target.src("yv2")}
SEED = 24122190


def replay(k, x, t=ZERO):
    if k in models.FILES:
        return models.replay(k, x, t)
    return target.replay(k, x, t)


def get(k, s):
    return target.record(k, s) if k not in models.FILES else responses.load(k, s)


def detect(k):
    return models.capture(k) if k in models.FILES else target.capture(k)


def admitted(k, x):
    a = replay(k, x)
    if len(a) == len(x):
        return a, np.arange(len(x))
    if k in models.NEW or k == "yv2":
        return a, np.flatnonzero(x[:, 4] > 0.05)
    if k.startswith(("y5", "y7", "yolo5")):
        return a, np.flatnonzero(expit(x[:, 11]) * expit(x[:, 12]) > 0.05)
    raise ValueError(k)


def canonical(k, x):
    a, index = admitted(k, x)
    if len(a) != len(index):
        raise ValueError("Membership drift")
    z = a.copy()
    z[:, 5] = np.arange(len(z))
    visible = finish(z)
    mask = (visible[:, 4] >= 0.35) & (visible[:, 2:4] >= 2.0).all(1)
    ids = visible[mask, 5].astype(int)
    return a[ids], x[index[ids]]


def transform(k, im, u, v):
    fill = 0 if k.startswith(("scr", "ys", "ret", "yunet")) else 114
    canvas, r, dx, dy = letterbox(im, 640, fill)
    out = np.full_like(canvas, fill)
    x, y = max(0, u), max(0, v)
    w, h = 640 - abs(u), 640 - abs(v)
    out[y : y + h, x : x + w] = canvas[y - v : y - v + h, x - u : x - u + w]
    return out, np.array([r, dx, dy, u, v], "d")


def translated_pairs(k, net, x0, im, i, u, v):
    moved, geometry = transform(k, im, u, v)
    r, dx, dy, _, _ = geometry
    p, a = canonical(k, x0)
    q, b = canonical(k, net(moved))
    p[:, :4] *= r
    p[:, :2] += [dx, dy]
    q[:, :2] -= [u, v]
    ii, jj = mutual(p, q)
    p, q, a, b = p[ii], q[jj], a[ii], b[jj]
    inside = (p[:, :2] > 21).all(1) & ((p[:, :2] + p[:, 2:4]) < 619).all(1)
    inside &= (q[:, :2] > 21).all(1) & ((q[:, :2] + q[:, 2:4]) < 619).all(1)
    inside &= p[:, 5] == q[:, 5]
    n = inside.sum()
    return {
        "frame": np.full(n, i, np.int32),
        "geometry": np.broadcast_to(geometry, (n, 5)),
        "p": p[inside],
        "q": q[inside],
        "a": a[inside],
        "b": b[inside],
    }


def displacement(s, i):
    rng = np.random.default_rng([SEED, i, int(s == "real")])
    choices = np.array([-17, -13, -11, -7, -5, -3, -1, 1, 3, 5, 7, 11, 13, 17])
    return tuple(map(int, rng.choice(choices, 2)))


def pair_file(k, s):
    return LOCATION / f"{k}_{s}.npz"


def token(k, s):
    return (
        digest(FILES[k])
        + digest(HERE / "transport/shift.py")
        + digest(HERE / "fields.py")
        + s
    )


def checked(k, s):
    p = pair_file(k, s)
    ok = p.with_suffix(".ok")
    if not ok.exists():
        return False
    if ok.read_text() != token(k, s) + digest(p):
        raise ValueError("Changed acquisition")
    return True


def read(k, s):
    if not checked(k, s):
        raise FileNotFoundError(pair_file(k, s))
    with np.load(pair_file(k, s), allow_pickle=False) as z:
        return dict(z)


def collect(keys):
    for s in ("field", "real"):
        todo = [k for k in keys if not checked(k, s)]
        if not todo:
            continue
        images = list(responses.images(s))
        for k in todo:
            t = perf_counter()
            baseline = get(k, s)
            net = detect(k)
            obs = [
                translated_pairs(k, net, baseline[name], im, i, *displacement(s, i))
                for i, (name, im) in enumerate(images)
            ]
            batch = {field: np.concatenate([x[field] for x in obs]) for field in obs[0]}
            p = pair_file(k, s)
            with p.with_suffix(".tmp").open("wb") as f:
                np.savez(f, **batch)
            p.with_suffix(".tmp").replace(p)
            p.with_suffix(".ok").write_text(token(k, s) + digest(p))
            print(
                s,
                k,
                len(batch["p"]),
                np.bincount(batch["p"][:, 5].astype(int), minlength=3),
                round(perf_counter() - t, 1),
                flush=True,
            )
            del net, baseline, batch, obs
        del images


if __name__ == "__main__":
    first = [
        "y5n",
        "y7s",
        "yolo11n",
        "scrfd05",
        "m6n",
        "ys25",
        "yunet",
        "retina50",
        "yv2",
    ]
    collect(sys.argv[1:] or first + sorted(set(FILES) - set(first)))
