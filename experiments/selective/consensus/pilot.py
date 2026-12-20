"""Development-only candidate diagnostics. Hides one fifth of public images while tuning."""

from time import perf_counter

import numpy as np

from .dev import Public, train
from .public import OUT, WORK, annotations, write


class Table:
    def __init__(self, e, v):
        self.e = e
        self.v = v
        self.rows, self.j = np.nonzero(v[:, :, 4] > 0)
        self.n = len(v)
        a = v[self.rows, self.j]
        self.x = a[:, 0] + 0.5 * a[:, 2]
        self.y = a[:, 1] + 0.5 * a[:, 3]
        self.w = a[:, 2]
        self.h = a[:, 3]
        self.p, self.sim, self.u, self.q = a[:, 4:].T.copy()
        self.side = np.sqrt(self.w * self.h)
        self.sigma = (0.03 + 1.12 / np.maximum(1, self.u)) * (
            1 + np.maximum(0, self.u - 165) / 430
        )
        self.dx = np.clip((96 - self.side) / 40, 0, 1) * (-0.5)
        self.dy = self.by([1.0, -0.1, -0.2, 0.17])
        self.dw = self.by([-0.5, -0.07, 0.08, -0.5])
        self.dh = self.by([-0.28, -0.14, 0.02, -0.7])

    def by(self, vec):
        return np.asarray(vec, dtype="f")[self.j]

    def add(self, v):
        return np.bincount(self.rows, v, minlength=self.n)

    def top(self, v):
        a = np.zeros(self.n)
        np.maximum.at(a, self.rows, v)
        return a

    def geometry(
        self,
        gamma=2.0,
        power=1.5,
        noise=2.0,
        dx=0,
        dy=0,
        dw=0,
        dh=0,
        growth=0.0,
        log=True,
        mult=(1.0, 1.0, 1.0, 1.0),
        axis=None,
    ):
        z = self.q**gamma * self.sim**power / (self.sigma**noise) * self.by(mult)
        mass = self.add(z).clip(1e-12)

        def mean(v):
            return self.add(z * v) / mass

        np.clip(self.side, 1, 128)
        w = (self.w + dw * self.dw + growth).clip(0.4)
        h = (self.h + dh * self.dh + growth).clip(0.4)
        x = mean(self.x + dx * self.dx)
        y = mean(self.y + dy * self.dy)
        w0, h0 = (
            (np.exp(mean(np.log(w))), np.exp(mean(np.log(h))))
            if log
            else (mean(w), mean(h))
        )
        return np.column_stack([x - 0.5 * w0, y - 0.5 * h0, w0, h0]).astype("f")

    def score(
        self,
        rate=0.73,
        amp=1.0,
        overlap=0.65,
        power=1.0,
        weight=(1, 1, 1, 1),
        penalty=0.0,
    ):
        q = self.q * self.by(weight)
        top = self.top(q)
        support = self.add(q**power * np.minimum(self.sim / overlap, 1.0)) - top**power
        return top**amp + (1 - top**amp) * (-np.expm1(-rate * np.maximum(support, 0.0)))


def trial():
    e, v = train()
    tab = Table(e, v)
    res = {}
    s = tab.score()
    for tag, kw in [
        ("dynamic", {}),
        ("x", {"dx": 1}),
        ("xy", {"dx": 1, "dy": 1}),
        ("xywh", {"dx": 1, "dy": 1, "dw": 1, "dh": 1}),
        ("size", {"dx": 1, "dy": 1, "dw": 1, "dh": 1, "growth": 0.5}),
        ("small", {"dx": 1, "dy": 1, "dw": 0.5, "dh": 0.5, "growth": 0.2}),
        ("linear", {"dx": 1, "dy": 1, "dw": 1, "dh": 1, "log": False}),
    ]:
        start = perf_counter()
        coords = tab.geometry(**kw)
        matched = e.closest(coords)
        ap = e.metrics(matched, s)
        res[tag] = ap.tolist()
        print(tag, np.round(ap, 4), round(perf_counter() - start, 3), flush=True)
    for rate in [0, 0.25, 0.5, 0.73, 1, 1.25, 1.5, 2.0, 3.0, 4.0]:
        s = tab.score(rate=rate)
        print("rank", rate, np.round(e.metrics(matched, s), 4), flush=True)
    write(OUT / "pilot.json", res)


def validate():
    data = np.load(WORK / "dynamic.npz", allow_pickle=False)
    keys = list(annotations())
    e = Public(keys, np.diff(data["index"]))
    pred = data["pred"]
    ap = e.metrics(e.closest(pred[:, :4]), pred[:, 4])
    print("Reference quadrant dynamic", ap, flush=True)


if __name__ == "__main__":
    validate()
    trial()
