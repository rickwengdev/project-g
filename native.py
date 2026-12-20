"""Apple Silicon, FP32 batch-one inference on the two local, verified ONNX graphs."""

import ctypes as ct
import hashlib
from functools import lru_cache

from engine import MODELS, ROOT, aligned, np
from portrait import TAPS

DIGESTS = {
    "det_500m.onnx": "5e4447f50245bbd7966bd6c0fa52938c61474a04ec7def48753668a9d8b4ea3a",
    "w600k_mbf.onnx": "9cc6e4a75f0e2bf0b1aed94578f144d15175f357bdc05e815e5c4a02b319eb4f",
}


@lru_cache
def lib():
    path = ROOT / ".native/libproject_g.dylib"
    if not path.is_file():
        raise FileNotFoundError("請在 Apple Silicon Mac 執行 ./build_native.sh 建置原生算子。")
    api = ct.CDLL(str(path))
    api.g_conv.argtypes = [ct.c_void_p] * 5 + [ct.c_int] * 8
    api.g_upsample_add.argtypes = [ct.c_void_p] * 3 + [ct.c_int] * 3
    api.g_conv.restype = api.g_upsample_add.restype = None
    api.g_input.argtypes = [ct.c_void_p] * 2 + [ct.c_int, ct.c_float]
    api.g_input.restype = None
    api.g_nms.argtypes = [ct.c_void_p, ct.c_int, ct.c_float, ct.c_void_p]
    api.g_nms.restype = ct.c_int
    api.g_neighbors.argtypes = [ct.c_void_p] * 4 + [ct.c_int, ct.c_void_p]
    api.g_neighbors.restype = None
    api.g_stem.argtypes = [ct.c_void_p] * 4 + [ct.c_int] * 2
    api.g_stem.restype = None
    return api


def prepare(canvas, scale):
    if canvas.dtype != np.uint8 or canvas.size % 16 or not 0 < canvas.size <= 2048 * 2048 * 3:
        raise ValueError("expected complete uint8 tiles")
    src = np.ascontiguousarray(canvas)
    x = np.empty(src.shape, np.float32)
    lib().g_input(src.ctypes.data, x.ctypes.data, x.size, scale)
    return x


def pack(weights, groups):
    k = weights.shape[1]
    if groups == 1:
        packed = weights.transpose(2, 3, 1, 0)
    else:
        if k == 2:
            weights = weights.copy()
            weights[1::2] = weights[1::2, ::-1]
        packed = weights.transpose(1, 2, 3, 0)
    return np.ascontiguousarray(packed)


class Conv:
    def __init__(self, node, params, activation):
        from onnx import helper

        self.src = node.input[0]
        self.dst = (activation or node).output[0]
        attr = {a.name: helper.get_attribute_value(a) for a in node.attribute}
        self.stride = attr["strides"][0]
        self.groups = attr["group"]
        weights = params[node.input[1]]
        self.out, channels, self.kernel, _ = weights.shape
        self.channels = channels * self.groups
        if self.src == "input.1":
            weights = weights[:, ::-1]
        self.paired = self.channels == 3 and self.out == 16
        if self.paired:
            stem = pack(weights, self.groups).reshape(3, 9, 16)
            self.weights = np.zeros((3, 16, 32), np.float32)
            self.weights[:, :9, :16] = stem
            self.weights[:, 6:15, 16:] = stem
        else:
            self.weights = pack(weights, self.groups)
        self.bias = params[node.input[2]]
        self.slope = None
        if activation and activation.op_type == "PRelu":
            self.slope = params[activation.input[1]]
        self.args = (
            self.weights.ctypes.data,
            self.bias.ctypes.data,
            self.slope.ctypes.data if self.slope is not None else None,
        )
        self.spec = (self.out, self.kernel, self.stride, self.groups, int(activation is not None))
        self.call = lib().g_conv

    def __call__(self, x):
        h, w, c = x.shape
        if (
            c != self.channels
            or x.dtype != np.float32
            or not x.flags.c_contiguous
            or not 0 < min(h, w) <= max(h, w) <= 2048
        ):
            raise ValueError("unexpected convolution input")
        s = self.stride
        y = np.empty(((h + s - 1) // s, (w + s - 1) // s, self.out), np.float32)
        if self.paired:
            if h % 2 or w % 4:
                raise ValueError("incomplete stride tiles")
            lib().g_stem(x.ctypes.data, y.ctypes.data, *self.args[:2], h, w)
        else:
            self.call(x.ctypes.data, y.ctypes.data, *self.args, h, w, c, *self.spec)
        return y


class Network:
    def __init__(self, filename):
        import onnx
        from onnx import numpy_helper

        raw = (MODELS / filename).read_bytes()
        if hashlib.sha256(raw).hexdigest() != DIGESTS[filename]:
            raise ValueError("Cannot use unrecognized weights with native kernels")
        graph = onnx.load_from_string(raw).graph
        params = {x.name: numpy_helper.to_array(x) for x in graph.initializer}
        # Fixed topology is verified by digest before relying on node indices.
        self.ops = []
        resize = {}
        for i, node in enumerate(graph.node):
            if i in (101, 102, 119, 120, 137, 138):
                continue
            if i in (100, 118, 136):
                # Pack the three detection outputs into one channel-aligned convolution.
                for j in (1, 2):
                    p = np.concatenate([params[o.input[j]] for o in graph.node[i : i + 3]])
                    params[node.input[j]] = np.pad(p, [(0, 2)] + [(0, 0)] * (p.ndim - 1))
            kind = node.op_type
            if kind == "Conv":
                next_node = graph.node[i + 1]
                act = next_node if next_node.op_type in ("Relu", "PRelu") else None
                conv = Conv(node, params, act)
                self.ops.append((conv.dst, conv.src, None, conv))
            elif kind == "Resize":
                resize[node.output[0]] = node.input[0]
            elif kind == "Add":
                left, right = node.input
                self.ops.append(
                    (node.output[0], left, resize.get(right, right), "up" if right in resize else "add")
                )
        self.free = {}
        for to, a, b, fn in self.ops:
            for key in (a, b):
                if key and key not in TAPS:
                    self.free[key] = to
        if "fc.weight" in params:
            self.fc = np.ascontiguousarray(
                params["fc.weight"].reshape(512, 64, 49).transpose(0, 2, 1)
            ).reshape(512, -1)
            self.factor = params["features.weight"] / np.sqrt(params["features.running_var"] + 1e-5)
            self.offset = (params["fc.bias"] - params["features.running_mean"]) * self.factor + params[
                "features.bias"
            ]

    def forward(self, x):
        t = {"input.1": x}
        for to, a, b, fn in self.ops:
            if b is None:
                t[to] = fn(t[a])
            elif fn == "add":
                t[to] = t[a] + t[b]
            else:
                h, w, c = t[a].shape
                if t[b].shape != (h // 2, w // 2, c):
                    raise ValueError("input sizes must be multiples of 32")
                t[to] = np.empty_like(t[a])
                lib().g_upsample_add(t[b].ctypes.data, t[a].ctypes.data, t[to].ctypes.data, h, w, c)
            for name in (a, b):
                if self.free.get(name) == to:
                    del t[name]
        return t


class NativeEncoder(Network):
    def __init__(self):
        super().__init__("w600k_mbf.onnx")

    def encode(self, crop):
        if crop.shape != (112, 112, 3):
            raise ValueError("expected aligned crop")
        x = prepare(crop, 1 / 127.5)
        t = self.forward(x)
        v = (self.fc @ t["513"].ravel()) * self.factor + self.offset
        z = np.concatenate([t[k].mean(axis=(0, 1)) for k in TAPS])
        return v, z

    def __call__(self, image, face):
        return self.encode(aligned(image, face))


class NativeSCRFD(Network):
    def __init__(self):
        super().__init__("det_500m.onnx")

    def infer(self, canvas):
        h, w = canvas.shape[:2]
        if h % 32 or w % 32 or max(h, w) > 2048 or min(h, w) < 32 or canvas.shape != (h, w, 3):
            raise ValueError("invalid canvas dimensions")
        t = self.forward(prepare(canvas, 1 / 128))
        heads = [t[key].reshape(-1, 32) for key in ("437", "462", "487")]
        return (
            [1 / (1 + np.exp(-r[:, :2].reshape(-1, 1))) for r in heads]
            + [r[:, 2:10].reshape(-1, 4) for r in heads]
            + [r[:, 10:30].reshape(-1, 10) for r in heads]
        )


def decode_level(score, box, points, level, w, cutoff):
    ids = np.flatnonzero(score.ravel() > cutoff)
    if not len(ids):
        return None
    cols = w // level
    yy, xx = np.divmod(ids // 2, cols)
    grid = np.column_stack((xx, yy)).astype(np.float32) * level
    dist = box[ids] * level
    pts = points[ids].reshape(-1, 5, 2) * level + grid[:, None, :]
    return np.column_stack(
        (grid - dist[:, :2], dist[:, :2] + dist[:, 2:], pts.reshape(-1, 10), score[ids])
    )


def resized(im, size):
    from engine import cv2

    h, w = im.shape[:2]
    ratio = size / max(h, w)
    # Stay on the 32-pixel stride grid and never run large empty padding areas.
    nw, nh = [max(32, 32 * round(v * ratio / 32)) for v in (w, h)]
    if (nw, nh) == (w, h):
        return im
    return cv2.resize(im, (nw, nh))


def proposals(net, image, size, threshold):
    canvas = resized(image, size)
    h, w = canvas.shape[:2]
    out = net.infer(canvas)
    rows = [
        decode_level(out[i], out[i + 3], out[i + 6], step, w, threshold)
        for i, step in enumerate((8, 16, 32))
    ]
    keep = [r for r in rows if r is not None]
    if not keep:
        return np.empty((0, 15), np.float32)
    rows = np.vstack(keep)
    rows[:, :14:2] *= image.shape[1] / w
    rows[:, 1:14:2] *= image.shape[0] / h
    return rows
