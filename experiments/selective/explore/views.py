"""Shared source graph, image-plane transform, and decoding for open multiscale studies."""

from __future__ import annotations

import hashlib

import cv2
import numpy as np
import onnx

if __package__:
    from ..heavy import resolution
else:
    import resolution

THRESHOLD = 0.05
STRIDES = (8, 16, 32)
NMS = 0.4
MAX = 750


def model_graph(key, source, edge, expected, *, coreml=False):
    if hashlib.sha256(source).hexdigest() != expected:
        raise ValueError("Wrong model")
    if key in resolution.DIGEST:
        return resolution.resize(
            key, source, edge, edge, coreml=coreml, expected_sha256=expected
        )
    if key not in ("scrfd05", "scrfd10", "scrfd34") or edge % 32 or edge < 128:
        raise ValueError(key)
    graph = onnx.load_model_from_string(source)
    if len(graph.graph.input) != 1 or len(graph.graph.output) not in (6, 9):
        raise ValueError("SCRFD")
    v = graph.graph.input[0].type.tensor_type.shape.dim
    v[0].dim_value = 1
    v[2].dim_value = edge
    v[3].dim_value = edge
    del graph.graph.value_info[:]
    for i, tensor in enumerate(graph.graph.output):
        n = edge // STRIDES[i % 3]
        tensor.type.tensor_type.shape.dim[0].dim_value = 2 * n * n
    onnx.checker.check_model(graph)
    raw = graph.SerializeToString()
    return raw, {
        "source_sha256": expected,
        "execution_sha256": hashlib.sha256(raw).hexdigest(),
        "shape": [edge, edge],
        "nodes": len(graph.graph.node),
    }


def prepare(im, k, size, flip=False, crop=None):
    h, w = im.shape[:2]
    x0, y0, x1, y1 = crop or (0, 0, w, h)
    if not (0 <= x0 < x1 <= w and 0 <= y0 < y1 <= h):
        raise ValueError("Invalid crop")
    img = im[y0:y1, x0:x1]
    if flip:
        img = cv2.flip(img, 1)
    h, w = img.shape[:2]
    r = size / max(h, w)
    sh, sw = max(1, round(h * r)), max(1, round(w * r))
    dx, dy = (size - sw) // 2, (size - sh) // 2
    scr = k.startswith("scr")
    canvas = np.full((size, size, 3), 0 if scr else 114, "u1")
    canvas[dy : dy + sh, dx : dx + sw] = cv2.resize(
        img, (sw, sh), interpolation=cv2.INTER_LINEAR
    )
    a = cv2.dnn.blobFromImage(
        canvas,
        1.0 / 128 if scr else 1.0 / 255,
        mean=(127.5,) * 3 if scr else (0.0,) * 3,
        swapRB=True,
    )
    return a, (r, dx, dy), (x0, y0, x1, y1)


def proposals(k, output, edge, geom, threshold=THRESHOLD):
    if k in resolution.DIGEST:
        return resolution.proposals(k, output, edge, edge, geom, cut=threshold)
    if not k.startswith("scr") or len(output) not in (6, 9):
        raise ValueError(k)
    r, x, y = geom
    rows = []
    for i, s in enumerate(STRIDES):
        n = edge // s
        probs = output[i].reshape(-1)
        dist = output[i + 3].reshape(-1, 4)
        if len(probs) != 2 * n * n or len(dist) != len(probs):
            raise ValueError("Grid changed")
        ids = np.flatnonzero(probs > threshold)
        gy, gx = np.divmod(ids // 2, n)
        d = dist[ids] * s
        a = np.empty((len(ids), 6), "f")
        a[:, 0] = gx * s - d[:, 0]
        a[:, 1] = gy * s - d[:, 1]
        a[:, 2:4] = d[:, :2] + d[:, 2:]
        a[:, :2] -= (x, y)
        a[:, :4] /= r
        a[:, 4] = probs[ids]
        a[:, 5] = i
        rows.append(a)
    return np.concatenate(rows)


def suppress(x, native, threshold=THRESHOLD):
    """Mirror original NMS, retaining the detector stride for surviving boxes."""
    if x.ndim != 2 or x.shape[1] != 6 or not np.isfinite(x).all():
        raise ValueError("Invalid decoded outputs")
    if len(x) > 5000:
        x = x[np.argsort(-x[:, 4], kind="stable")[:5000]]
    if len(x) == 0:
        return x
    if len(x) < 48:
        keep = np.asarray(
            cv2.dnn.NMSBoxes(x[:, :4].tolist(), x[:, 4].tolist(), threshold, NMS),
            dtype=int,
        ).ravel()
    else:
        z = np.zeros((len(x), 15), "f")
        z[:, :4] = x[:, :4]
        z[:, 4] = np.arange(len(x))
        z[:, 14] = x[:, 4]
        if native is not None:
            ids = np.empty(len(x), "i")
            count = native._api.g_nms(z.ctypes.data, len(x), 1024, ids.ctypes.data)
            if not 0 < count <= len(x):
                raise ValueError("Native NMS")
            keep = ids[:count]
        else:
            from silicon import indexed_nms

            keep = indexed_nms(z, 1024)[:, 4].astype(int)
    result = x[keep[:MAX]].copy()
    result[:, 5] = 8 << result[:, 5].astype(int)
    return result


def infer(raw, k, size, geom, crop, flipped, native=None, extended=False):
    # Preserve the exact legacy >.05 pass. Lower confidence rows from the
    # same tensors form a distinct experimental supplement for YOLO only.
    cut = 0.005 if extended and k in resolution.DIGEST else THRESHOLD
    x = proposals(k, raw, size, geom, threshold=cut)
    result = suppress(x[x[:, 4] > THRESHOLD] if cut < THRESHOLD else x, native)
    if cut < THRESHOLD and len(result) < MAX:
        complete = suppress(x, native, cut)
        lim = min(MAX - len(result), max(128, 2 * len(result)))
        extra = complete[complete[:, 4] <= THRESHOLD][:lim]
        result = np.vstack((result, extra))
    x0, y0, x1, _ = crop
    if flipped:
        result[:, 0] = x1 - x0 - result[:, 0] - result[:, 2]
    result[:, :2] += (x0, y0)
    if not np.isfinite(result).all() or (np.diff(result[:, 4]) > 0).any():
        raise ValueError("Bad view order")
    return result
