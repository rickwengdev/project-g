"""MobileNet layers: cached last-convolution inputs, the two cut layers and one cell of the grid."""

from . import threads

import io
import zipfile

import numpy as np
import torch
from PIL import Image

from experiments.operator_routes.common import images, mobilenet
from experiments.universal_delta import prior

from . import core

ROOT = images.ROOT
CACHE = ROOT / "data/operator_routes/prior_damping"
RESIZE = {"large": 232, "small": 256}
VIEWS = 10
torch.set_num_threads(threads.COUNT)


def photo_split(name):
    """dev_*: the 3,000 probe photos. pool / evaluation: the other 2,000 in permutation order."""
    with zipfile.ZipFile(images.ARCHIVE) as z:
        names = sorted(n for n in z.namelist() if n.endswith(".jpg"))
    order = [names[i] for i in np.random.default_rng(0).permutation(len(names))]
    parts = {
        "dev_pool": order[:600], "dev_evaluation": order[2000:3000],
        "pool": order[3000:4000], "evaluation": order[4000:5000],
    }
    assert len(order) == 5000 and not set(order[:3000]) & set(order[3000:])
    assert not set(parts["pool"]) & set(parts["evaluation"])
    return parts[name]


def crops(data, resize, count, crop=224):
    """View 0 is the centre crop of images.photo, then its flip, then the four corners and flips."""
    im = Image.open(io.BytesIO(data)).convert("RGB")
    w, h = im.size
    s = resize / min(w, h)
    x = np.asarray(im.resize((round(w * s), round(h * s)), Image.BILINEAR))
    bottom, right = x.shape[0] - crop, x.shape[1] - crop
    places = [(bottom // 2, right // 2), (0, 0), (0, right), (bottom, 0), (bottom, right)]
    out = []
    for i, j in places:
        c = x[i : i + crop, j : j + crop]
        out += [c, c[:, ::-1]]
    return np.stack(out[:count])


def cache(size, split):
    """Inputs of the last convolution, (photos, views, positions, channels), float32."""
    path = CACHE / f"{size}_{split}.npy"
    if not path.exists():
        CACHE.mkdir(parents=True, exist_ok=True)
        views = 1 if split.endswith("evaluation") else VIEWS
        body = mobilenet.load(size).features[:-1]
        out = []
        with zipfile.ZipFile(images.ARCHIVE) as z, torch.inference_mode():
            for n in photo_split(split):
                u = body(images.tensor(crops(z.read(n), RESIZE[size], views)))
                out.append(u.flatten(2).transpose(1, 2).numpy())
        part = path.with_suffix(".part.npy")
        np.save(part, np.stack(out))
        part.replace(path)
    return np.load(path, mmap_mode="r")


def hardswish(t):
    return t * np.clip(t + 3, 0, 6) / 6


class Tail:
    """Weights behind the last convolution, in float64, and its position activations."""

    def __init__(self, size):
        net = mobilenet.load(size)
        conv, bn = net.features[-1][0], net.features[-1][1]
        a, b = net.classifier[0], net.classifier[3]
        f64 = lambda t: t.detach().double().numpy()  # noqa: E731
        self.filters, self.gain, self.shift = f64(conv.weight).reshape(len(bn.weight), -1), f64(bn.weight), f64(bn.bias)
        scale = self.gain / np.sqrt(f64(bn.running_var) + bn.eps)
        self.conv = (scale[:, None] * self.filters).T.astype("f")
        self.offset = (self.shift - scale * f64(bn.running_mean)).astype("f")
        self.W1, self.b1, self.W2, self.b2 = f64(a.weight).T, f64(a.bias), f64(b.weight).T, f64(b.bias)
        self.T0 = prior.moment(self.filters, self.shift, self.gain, "hardswish", centered=True)

    def positions(self, u):
        return hardswish(np.asarray(u, "f") @ self.conv + self.offset)


class Photos:
    """Unit values of both layers for the pool and the evaluation photos of one network."""

    def __init__(self, size, pool, evaluation):
        self.tail, self.u = Tail(size), cache(size, pool)
        pooled = lambda u: np.stack([self.tail.positions(v).mean(-2) for v in u]).astype("d")  # noqa: E731
        self.X = pooled(self.u)
        self.X_eval = pooled(cache(size, evaluation))[:, 0]


class Pooled:
    has_positions = has_views = True
    has_pushed = False

    def __init__(self, data):
        t = data.tail
        self.data, self.W, self.b, self.keep_count = data, t.W1, t.b1, len(t.W1) // 2
        self.W2, self.b2 = t.W2.astype("f"), t.b2.astype("f")
        self.linear = np.outer(t.gain, t.gain) * unit_gram(t.filters)
        self.first = prior.moment(t.filters, t.shift, t.gain, "hardswish", order=1, centered=True)
        self.ref = core.log_softmax(self.logits(data.X[:, 0] @ self.W + self.b))
        self.grams = {}

    def logits(self, Y):
        return hardswish(Y.astype("f")) @ self.W2 + self.b2

    def features(self, rows):
        return self.data.X[rows, 0]

    def kl(self, Y, rows):
        return core.divergence(self.ref[rows], self.logits(Y))

    def prepare(self, rows):
        """Within-input position scatter per fold, so that every subset is a sum."""
        self.rows, self.grams = rows, []
        for k in range(core.FOLDS):
            one = views = 0
            for i in np.array_split(rows[k :: core.FOLDS], max(1, len(rows) // 160)):
                h = self.data.tail.positions(self.data.u[np.sort(i)])
                h -= h.mean(2, keepdims=True)
                c, v = h[:, 0].reshape(-1, h.shape[-1]), h[:, 1:].reshape(-1, h.shape[-1])
                g = (c.T @ c).astype("d")
                one, views = one + g, views + g + (v.T @ v).astype("d")
            self.grams.append((one, views))

    def calibrate(self, rows):
        used = [k for k in range(core.FOLDS) if np.isin(self.rows[k :: core.FOLDS], rows).all()]
        assert sum(len(self.rows[k :: core.FOLDS]) for k in used) == len(rows)
        m, S = core.covariance(self.data.X[rows, 0])
        vm, vS = core.covariance(self.data.X[rows].reshape(-1, len(m)))
        Sw = core.trace_match(sum(self.grams[k][0] for k in used), np.trace(S))
        vSw = core.trace_match(sum(self.grams[k][1] for k in used), np.trace(vS))
        targets = core.common_targets(S, Sw, self.data.tail.T0, self.first, self.linear)
        return core.Calibration(m, S, Sw, vm, vS, vSw, targets)

    def evaluate(self, keep, w, b):
        return hardswish(self.data.X_eval[:, keep] @ w + b) @ self.data.tail.W2 + self.data.tail.b2


class Hidden:
    """The fully connected layer behind the pooled one. Needs the pooled layer prepared on the same rows."""

    has_positions = False
    has_views = has_pushed = True

    def __init__(self, data, pooled):
        t = data.tail
        self.data, self.pooled, self.W, self.b, self.keep_count = data, pooled, t.W2, t.b2, len(t.W2) // 2
        self.Z = hardswish(data.X @ t.W1 + t.b1)
        self.Z_eval = hardswish(data.X_eval @ t.W1 + t.b1)
        self.linear = t.W1.T @ t.W1
        self.ref = core.log_softmax((self.Z[:, 0] @ self.W + self.b).astype("f"))

    def features(self, rows):
        return self.Z[rows, 0]

    def kl(self, Y, rows):
        return core.divergence(self.ref[rows], Y)

    def pushed(self, rows, m, t):
        """Positions shrunk to the variance of the pooled features, then sent through the layer."""
        tail = self.data.tail
        h = tail.positions(self.data.u[np.sort(rows), 0]).reshape(-1, len(m))
        h -= h.mean(0)
        h *= np.sqrt(t * len(h) / (h**2).sum())
        z = hardswish((h + m.astype("f")) @ tail.W1.astype("f") + tail.b1.astype("f"))
        z -= z.mean(0)
        return (z.T @ z).astype("d") / len(z)

    def calibrate(self, rows):
        tail, prev = self.data.tail, self.pooled.calibrate(rows)
        m, S = core.covariance(self.Z[rows, 0])
        vm, vS = core.covariance(self.Z[rows].reshape(-1, len(m)))
        t = np.trace(prev.S)
        Sig = 0.5 * prev.S + 0.25 * prev.Sw + 0.25 * core.trace_match(tail.T0, t)
        a, V = prev.m @ tail.W1 + tail.b1, tail.W1.T @ Sig @ tail.W1
        T, first = (core.hermite(a, V, "hardswish", k) for k in (core.ORDER, 1))
        targets = core.common_targets(S, None, T, first, self.linear)
        targets["pushed"] = self.pushed(rows, prev.m, t)
        return core.Calibration(m, S, None, vm, vS, None, targets)

    def evaluate(self, keep, w, b):
        return self.Z_eval[:, keep] @ w + b


def unit_gram(filters):
    f = filters / np.linalg.norm(filters, axis=1, keepdims=True)
    return f @ f.T


def cell(layer, rows):
    """One draw. metrics: (arms, 4, photos), knobs: (arms, 2). Arms that do not apply stay NaN."""
    reference = layer.evaluate(np.arange(len(layer.W)), layer.W, layer.b)
    metrics = np.full((len(core.ARMS), 4, len(reference)), np.nan, "f")
    knobs = np.full((len(core.ARMS), 2), np.nan, "f")
    keep, fits = core.repair_all(layer, rows)
    for arm, (w, b, a, lam) in fits.items():
        i = core.ARMS.index(arm)
        metrics[i] = core.compare(reference, layer.evaluate(keep, w, b))
        knobs[i] = a, lam
    return metrics, knobs, keep
