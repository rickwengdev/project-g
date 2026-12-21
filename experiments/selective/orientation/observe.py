"""Matched self-predictions. Calibration only, no labels, no peer models."""

import json
import sys
from time import perf_counter

import numpy as np

from engine import cv2, letterbox

from .. import peers, responses
from ..common import HERE, OUT, ROOT, digest
from ..transport import shift

WORK = ROOT / "orientation"
REPORT = OUT / "orientation"
POLICY = HERE / "orientation/policy.json"
FILES = shift.FILES
ANGLES = (18.0, 30.0)


def schedule(s, i):
    b = i // 6 if s == "field" else i
    return ANGLES[b % 2], (b // 2) % 3


def rotations(angle):
    rad = np.deg2rad(angle)
    c, s = np.cos(rad), np.sin(rad)
    mat = np.array([[c, -s], [s, c]])
    return np.stack([np.diag([-1.0, 1.0]), mat, mat.T])


def views(k, im, angle):
    fill = 0 if k.startswith(("scr", "ys", "ret", "yunet")) else 114
    x, r, dx, dy = letterbox(im, 640, fill)
    z = [cv2.flip(x, 1)]
    for m in rotations(angle)[1:]:
        affine = np.column_stack([m, 319.5 - (m @ np.full(2, 319.5))])
        z.append(
            cv2.warpAffine(
                x,
                affine,
                (640, 640),
                flags=cv2.INTER_LINEAR,
                borderMode=cv2.BORDER_CONSTANT,
                borderValue=(fill,) * 3,
            )
        )
    return (r, dx, dy), z


def inside(p):
    return (
        (p[:, :2] > 3).all(1)
        & ((p[:, :2] + p[:, 2:4]) < 637).all(1)
        & (p[:, 2:4] >= 2.0).all(1)
    )


def pair(k, im, x0, net, s, i):
    angle, part = schedule(s, i)
    (r, dx, dy), group = views(k, im, angle)
    o, raw = shift.canonical(k, x0)
    o = o.astype("d")
    o[:, :4] *= r
    o[:, :2] += [dx, dy]
    keep = inside(o)
    rows = [o]
    for trans, z in zip(rotations(angle), group, strict=True):
        q, _ = shift.canonical(k, net(z))
        q = q[inside(q)].astype("d")
        restore = q.copy()
        restore[:, :2] = (
            (q[:, :2] + 0.5 * q[:, 2:4] - 320.0) @ trans + 320.0 - 0.5 * q[:, 2:4]
        )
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
        "angle": np.full(n, angle),
        "part": np.full(n, part, int),
    }


def path(k, s):
    return WORK / f"{k}_{s}.npz"


def token(k, s):
    return [
        s,
        digest(FILES[k]),
        digest(POLICY),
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
    for src in ["field", "real"] if case == "all" else [case]:
        gather(src, sys.argv[2:] or list(FILES))
