"""Deterministic analytic probe fields. No renderer labels enter calibration.

Coordinates, colours and spot layout are discarded before model response analysis.
No photo, precomputed activation map, or raster label is an input to this generator.
"""

import numpy as np

from engine import cv2

SEED = 910583


def stamp(rng, n):
    t = np.linspace(-1.7, 1.7, n, dtype="f")
    y, x = np.meshgrid(t, t, indexing="ij")
    degree = rng.uniform(-0.22, 0.22)
    x, y = (
        x * np.cos(degree) + y * np.sin(degree),
        y * np.cos(degree) - x * np.sin(degree),
    )
    x *= rng.uniform(1.0, 1.24)
    y *= rng.uniform(0.85, 1.06)
    dx = rng.uniform(-0.23, 0.23)

    def g(u, v, a, b):
        return np.exp(-0.5 * (((x - u) / a) ** 2 + ((y - v) / b) ** 2))

    def o(u, v, a, b, edge=0.05):
        return np.clip(
            (1.0 - ((x - u) / a) ** 2 - ((y - v) / b) ** 2) / edge + 0.5, 0, 1
        )

    z = np.full_like(x, rng.uniform(0.12, 0.9))
    surface = rng.uniform(0.52, 0.91)

    def blend(q, val):
        z[:] += q * (val - z)

    blend(o(0, -0.18, 1.03, 1.09, 0.15), rng.uniform(0.1, 0.38))
    blend(o(0, 1.26, 1.6, 0.48), rng.uniform(0.1, 0.42))
    blend(o(0, 0.9, 0.47, 0.5), 0.73 * surface)
    for s in (-1, 1):
        blend(o(s * 0.875, 0.08, 0.145, 0.23), 0.8 * surface)
    blend(o(0, 0.0, 0.91, 1.08, 0.11), surface * (0.7 + 0.3 * g(0.13, -0.2, 0.83, 1.1)))
    blend(
        o(rng.uniform(-0.4, 0.4), -1.1, 1.1, rng.uniform(0.35, 0.55)),
        rng.uniform(0.04, 0.32),
    )
    for s in (-1, 1):
        u = s * rng.uniform(0.29, 0.37) + dx
        v = rng.uniform(-0.165, -0.077)
        blend(0.4 * g(u, v - 0.05, 0.24, 0.16), 0.14)
        blend(o(u, v - 0.18, 0.196, 0.04, 0.35), 0.17)
        blend(o(u, v, 0.179, 0.074, 0.25), 0.91)
        blend(o(u, v, 0.063, 0.074, 0.24), 0.09)
        blend(o(u, v - 0.012, 0.192, 0.016, 0.4), 0.04)
        blend(0.17 * g(u, 0.23, 0.16, 0.19), 0.97)
    blend(0.45 * g(dx, 0.07, 0.075, 0.245), 1.0)
    blend(0.44 * g(dx, 0.236, 0.14, 0.052), 0.05)
    for s in (-1, 1):
        blend(0.45 * g(dx + s * 0.076, 0.211, 0.044, 0.02), 0.03)
    blend(o(dx, 0.47, 0.253, 0.064, 0.6), 0.48 * surface)
    blend(o(dx, 0.48, 0.249, 0.027, 0.3), 0.07)
    z = z * (1.0 + x * rng.uniform(-0.22, 0.22))
    color = np.array([0.81, 0.94, 1.04]) * rng.uniform(0.88, 1.08, size=3)
    return np.clip(z[:, :, None] * color * 255, 0, 255).astype(np.uint8)


def generate(index):
    rng = np.random.default_rng(SEED + index)
    count = (11, 7, 5, 3, 2, 1)[index % 6]
    img = np.full((640, 640, 3), rng.integers(35, 200, dtype=np.uint8), np.uint8)
    unit = 640 / count
    for j in range(count):
        for i in range(count):
            n = int(unit * rng.uniform(0.66, 1.0))
            x = int(unit * i + rng.uniform(0, unit - n))
            y = int(unit * j + rng.uniform(0, unit - n))
            im = stamp(rng, 80)
            img[y : y + n, x : x + n] = cv2.resize(
                im, (n, n), interpolation=cv2.INTER_AREA if n < 80 else cv2.INTER_LINEAR
            )
    img = cv2.GaussianBlur(img, (5, 5), rng.uniform(0.35, 1.5))
    noise = rng.normal(0, rng.uniform(0, 10), size=(640, 640, 1))
    return np.clip(img.astype("f") + noise, 0, 255).astype("uint8")
