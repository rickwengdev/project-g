"""Local linearization of SSD priors and YuNet's depthwise exponential box head."""

import numpy as np
import onnx
from onnx import numpy_helper as nh
from scipy.special import expit, logit

from engine import cv2, letterbox
from experiments.frontier.collect import priors
from experiments.frontier.runtime import Session, model_file

LOW = 0.05
SIDES = (80, 40, 20)


def models():
    return {k: model_file(k) for k in ["yunet", "retina50"]}


def capture(key, coreml=True, path=None):
    src = models()[key] if path is None else path
    net = Session(key, 640, coreml, file=src)
    prior = priors(640)
    levels = np.repeat(np.arange(3), [12800, 3200, 800])

    def run(img):
        canvas, r, x, y = letterbox(img, 640)
        if key == "retina50":
            b, s, _ = net.run(cv2.dnn.blobFromImage(canvas, mean=(104.0, 117.0, 123.0)))
            ids = np.flatnonzero(s[0, :, 1] > LOW)
            grid = prior[ids]
            # Grid in original pixels, with raw regression and foreground scores.
            return np.column_stack(
                [
                    levels[ids],
                    (grid[:, :2] - (x, y)) / r,
                    grid[:, 2:] / r,
                    b[0, ids],
                    s[0, ids, 1],
                    np.ones(len(ids)),
                ]
            ).astype("f")
        out = net.run(cv2.dnn.blobFromImage(canvas))
        parts = []
        for l, w in enumerate(SIDES):
            step = 640 // w
            obj = out[l + 3].ravel().clip(0, 1)
            cls = out[l].ravel().clip(0, 1)
            ids = np.flatnonzero(np.sqrt(obj * cls) > LOW)
            gy, gx = np.divmod(ids, w)
            scale = np.full(len(ids), step / r)
            parts.append(
                np.column_stack(
                    [
                        np.full(len(ids), l),
                        (gx * step - x) / r,
                        (gy * step - y) / r,
                        scale,
                        scale,
                        out[l + 6][0, ids],
                        obj[ids],
                        cls[ids],
                    ]
                )
            )
        return np.vstack(parts).astype("f")

    return run


def replay(key, cache, theta):
    a = cache
    t = theta[a[:, 0].astype(int)]
    retina = key == "retina50"
    # RetinaFace 1x1 outputs can mix channels, YuNet's depthwise filters
    # cannot. YuNet uses the constant center shift at width=height=2 strides.
    sv = 0.2 if retina else 1.0
    shift = (
        (a[:, 5:7] * 0.1 + t[:, :2] * (1 + 0.2 * a[:, 7:9]))
        if retina
        else (a[:, 5:7] + 2 * t[:, :2])
    )
    mid = a[:, 1:3] + shift * a[:, 3:5]
    size = np.exp(sv * a[:, 7:9] + t[:, 2:4]) * a[:, 3:5]
    p = a[:, 9].astype("d")
    pivot = logit(LOW if retina else LOW**2)
    if t[:, 4].any():
        p = expit(pivot + (logit(p) - pivot) * (1 + t[:, 4]))
    if not retina:
        p = np.sqrt(p * a[:, 10])
    out = np.column_stack([mid - 0.5 * size, size, p, a[:, 0]]).astype("f")
    return out[out[:, 4] > LOW]


def compile_model(key, theta, dest):
    t = np.asarray(theta, "d")
    if (
        t.shape != (3, 5)
        or not np.isfinite(t).all()
        or t[:, 4].min() <= -1
        or t[:, 4].max() > 0
    ):
        raise ValueError("Invalid transfer rule")
    m = onnx.load(models()[key])
    tensors = {i.name: i for i in m.graph.initializer}

    def update(i, fn):
        node = m.graph.node[i]
        if node.op_type != "Conv":
            raise ValueError(i)
        for j, k in enumerate(node.input[1:]):
            v = tensors[k]
            x = nh.to_array(v).copy().astype("d")
            fn(x, j == 1)
            v.CopyFrom(nh.from_array(x.astype("f"), k))

    for l, (dx, dy, dw, dh, rho) in enumerate(t):

        def box(x, bias, dx=dx, dy=dy, dw=dw, dh=dh):
            if key == "retina50":
                x[0::4] += 2 * dx * x[2::4]
                x[1::4] += 2 * dy * x[3::4]
                if bias:
                    x += np.tile([10 * dx, 10 * dy, 5 * dw, 5 * dh], 2)
            elif bias:
                x += [2 * dx, 2 * dy, dw, dh]

        def rank(x, bias, rho=rho):
            if key == "retina50":
                x[1::2] += rho * (x[1::2] - x[::2])
                if bias:
                    x[1::2] -= rho * logit(LOW)
            else:
                x *= 1 + rho
                if bias:
                    x -= rho * logit(LOW**2)

        if key == "retina50":
            update(196 + 10 * l, box)
            update(227 + 10 * l, rank)
        else:
            update(59 + 2 * l, box)
            update(65 + 2 * l, rank)
    onnx.checker.check_model(m)
    onnx.save(m, dest)
