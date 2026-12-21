"""Capture in-scale correspondences at two symmetric magnifications of a 640 canvas."""

import json
import sys
from time import perf_counter

import numpy as np

from engine import cv2, letterbox

from .. import peers, responses
from ..common import HERE, OUT, ROOT, digest
from ..orientation.observe import inside
from ..transport import shift

WORK = ROOT / "zoom"
REPORT = OUT / "zoom"
POLICY = HERE / "zoom/policy.json"
FILES = shift.FILES
SCALES = (0.28, 0.38)


def schedule(s, i):
    b = i // 6 if s == "field" else i
    return SCALES[b % 2], (b // 2) % 3


def views(k, im, value):
    fill = 0 if k.startswith(("scr", "ys", "ret", "yunet")) else 114
    x, r, dx, dy = letterbox(im, 640, fill)
    group = []
    for alpha in (1 - value, 1 + value):
        m = np.column_stack([np.eye(2) * alpha, np.full(2, 319.5 * (1 - alpha))])
        group.append(
            cv2.warpAffine(
                x,
                m,
                (640, 640),
                flags=cv2.INTER_LINEAR,
                borderMode=cv2.BORDER_CONSTANT,
                borderValue=(fill,) * 3,
            )
        )
    return (r, dx, dy), group


def pair(k, im, x0, net, s, i):
    amount, part = schedule(s, i)
    (r, dx, dy), views0 = views(k, im, amount)
    o, raw = shift.canonical(k, x0)
    o = o.astype("d")
    o[:, :4] *= r
    o[:, :2] += [dx, dy]
    keep = inside(o)
    rows = [o]
    for alpha, z in zip((1 - amount, 1 + amount), views0, strict=True):
        q, _ = shift.canonical(k, net(z))
        q = q[inside(q)].astype("d")
        restore = q.copy()
        restore[:, :2] = (q[:, :2] - 320.0) / alpha + 320.0
        restore[:, 2:4] /= alpha
        ids, other = peers.mutual(o, restore)
        new = np.zeros_like(o)
        new[ids] = q[other]
        keep &= (new[:, 4] >= 0.35) & (new[:, 5] == o[:, 5])
        rows.append(new)
    n = int(keep.sum())
    return {
        "boxes": np.stack(rows, axis=1)[keep],
        "raw": raw[keep],
        "frame": np.full(n, i, int),
        "r": np.full(n, r),
        "amount": np.full(n, amount),
        "part": np.full(n, part, int),
    }


def path(k, s):
    return WORK / f"{k}_{s}.npz"


def token(k, s):
    return [
        s,
        digest(FILES[k]),
        digest(POLICY),
        digest(HERE / "zoom/observe.py"),
        digest(HERE / "orientation/observe.py"),
        digest(HERE / "fields.py"),
        digest(HERE / "transport/shift.py"),
        digest(HERE / "responses.py"),
    ]


def valid(k, s):
    p = path(k, s)
    f = p.with_suffix(".ok")
    if not f.exists():
        return False
    if json.loads(f.read_text()) != token(k, s) + [digest(p)]:
        raise ValueError("Acquisition changed")
    return True


def data(k, s):
    if not valid(k, s):
        raise FileNotFoundError(k)
    with np.load(path(k, s)) as z:
        return dict(z)


def gather(s, keys):
    pending = [k for k in keys if not valid(k, s)]
    if not pending:
        return
    batch = list(responses.images(s))
    for k in pending:
        t0 = perf_counter()
        original = shift.get(k, s)
        net = shift.detect(k)
        points = [
            pair(k, im, original[name], net, s, i) for i, (name, im) in enumerate(batch)
        ]
        values = {j: np.concatenate([v[j] for v in points]) for j in points[0]}
        if any(not np.isfinite(v).all() for v in values.values()):
            raise ValueError(k)
        p = path(k, s)
        p.parent.mkdir(exist_ok=True, parents=True)
        with p.with_suffix(".tmp").open("wb") as out:
            np.savez(out, **values)
        p.with_suffix(".tmp").replace(p)
        p.with_suffix(".ok").write_text(json.dumps(token(k, s) + [digest(p)]))
        print(
            k,
            s,
            len(values["frame"]),
            np.bincount(values["part"], minlength=3),
            round(perf_counter() - t0, 2),
            flush=True,
        )
        del net, original


if __name__ == "__main__":
    case = sys.argv[1]
    if case not in ("field", "real", "all"):
        raise ValueError(case)
    for s in ["field", "real"] if case == "all" else [case]:
        gather(s, sys.argv[2:] or list(FILES))
