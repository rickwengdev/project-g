"""Source-balanced calibration in signed 3x3 spatial modes of the existing head."""

import numpy as np
from scipy.special import logit

from experiments.frontier.wider_ap import flags
from experiments.robust.data import truth
from experiments.single.head import decode, explicit
from experiments.single.learn import matches

from .cache import DATA, load
from .eval import DOMAINS, SCALES


def tiny(op):
    with np.load(DATA / "geometry.npz") as p:
        stock = p["stock"]
        stock[0, :, 2:6] = p[op][0, :, 2:6]
    return stock


def patches(domain, split):
    return np.load(DATA / f"patch_{domain}_{split}.npy", mmap_mode="r")


def training(domain, geometry):
    gt = truth(domain, "fit")
    n = 0
    rows = []
    for name, roi, raw, ids in load(domain, "fit"):
        p, anchor = decode(explicit(raw, ids, SCALES, geometry), ids, roi, True)
        pick = (ids[anchor // 2] < 6400) & (anchor % 2 == 0)
        box, valid = gt[name]
        if pick.any():
            if len(box):
                keep, hits = flags(p, box, valid[:, None])
                pick &= keep[:, 0]
                quality = matches(p, box)[0] * hits[:, 0]
                hit = hits[:, 0]
            else:
                hit = quality = np.zeros(len(p))
            rows.append(
                np.column_stack((anchor[pick] // 2 + n, logit(p[pick, 4]), hit[pick], quality[pick]))
            )
        n += (ids < 6400).sum()
    p = patches(domain, "fit")
    if len(p) != n:
        raise ValueError("Bad patch count")
    rows = np.vstack(rows)
    return rows[:, 1:], p[rows[:, 0].astype(int)].astype("f").reshape(-1, 80, 9)


def modes():
    # Orthonormal central, even, horizontal and vertical odd modes.
    m = np.zeros((4, 9))
    m[0, 4] = 1
    m[1, [1, 3, 5, 7]] = 0.5
    m[2, [3, 5]] = [-(0.5**0.5), 0.5**0.5]
    m[3, [1, 7]] = [-(0.5**0.5), 0.5**0.5]
    return m


def fit(rows, patch, dset, mode_count=4, shrink=0.1, quality=0.2):
    basis = modes()[:mode_count]
    x = (patch.reshape(-1, 9) @ basis.T.astype("f")).reshape(len(patch), -1).astype("d")
    z, hit, iou = rows.T
    # Regress on information not explained by the old score. Equalize
    # domains and assign greater weight to ambiguous score bins.
    bins = np.floor((z + 3) * 2).astype(int).clip(0, 10) + 11 * dset
    counts = np.bincount(bins)
    w = 1 / np.maximum(counts[bins], 100)
    w /= w.sum()
    design = np.column_stack((z, np.ones_like(z)))
    regression = np.linalg.solve((design.T * w) @ design, (design.T * w) @ x)
    x -= design @ regression
    target = (1.0 - quality) * hit + quality * iou
    for g in np.unique(bins):
        v = bins == g
        target[v] -= target[v].mean()
    cov = (x.T * w) @ x
    coeff = np.linalg.solve(
        cov + np.eye(len(cov)) * shrink * np.trace(cov) / len(cov), (x.T * w) @ target
    )
    norm = np.sqrt(np.dot(w, (x @ coeff) ** 2))
    coeff /= norm
    patch_filter = coeff.reshape(80, -1) @ basis
    return np.r_[patch_filter.ravel(), -regression @ coeff].astype("f")


def run():
    geom = tiny("blend0.75")
    batch = [training(d, geom) for d in DOMAINS]
    rows = np.vstack([x[0] for x in batch])
    patch = np.vstack([x[1] for x in batch])
    source = np.repeat(np.arange(len(batch)), [len(x[0]) for x in batch])
    arms = {}
    for k, n, s, q in (
        ("center", 1, 0.1, 0.2),
        ("even", 2, 0.1, 0.2),
        ("signed", 4, 0.1, 0.2),
        ("strong", 4, 1.0, 0.2),
        ("hit", 4, 0.1, 0.0),
    ):
        arms[k] = fit(rows, patch, source, n, s, q)
        print(k, arms[k][-2:], flush=True)
    for j, d in enumerate(DOMAINS):
        mask = source == j
        arms[d] = fit(rows[mask], patch[mask], source[mask])
    np.savez(DATA / "rank.npz", **arms)


if __name__ == "__main__":
    run()
