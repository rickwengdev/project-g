"""Additional geometric checks for crops, memes and repeated photographs.

This is a non-learning duplicate check, never a source of labels. Inputs are
the four source release pools plus all 853 Make ML files. No detector is used.
"""

from __future__ import annotations

import io
import json
from concurrent.futures import ThreadPoolExecutor
from zipfile import ZipFile

import cv2
import numpy as np

from .assets import DATA, MMD, sha
from .catalog import MASK, MASK_SHA, SRC, digest, encode, source_matrix, write_once
from .oi import CACHE

CACHE_FILE = DATA / "local.npz"
RESULT = DATA / "local.json"
POLICY = {
    "max_side": 640,
    "n_keypoints": 320,
    "orb_fast_threshold": 10,
    "band_bytes": 3,
    "max_bucket": 6,
    "shared_votes_min": 10,
    "hamming_max": 56,
    "ratio": 0.77,
    "ransac_px": 4.0,
    "min_strong_inliers": 10,
    "min_weak_inliers": 6,
    "strong_span": 0.10,
    "weak_span": 0.055,
}


def images():
    seen = set()
    if sha(MASK) != MASK_SHA:
        raise ValueError("Changed previous archive")
    with ZipFile(MASK) as z:
        for k in sorted(z.namelist()):
            if not k.endswith(".png"):
                continue
            b = z.read(k)
            h = digest(b)
            if h not in seen:
                seen.add(h)
                yield "old/" + h, b
    for s in ("afw", "pascal", "mmd", "oi"):
        rows = json.loads((SRC / (s + ".json")).read_bytes())["rows"]
        if s in ("afw", "pascal"):
            by_key = {k: b for k, b, *_ in source_matrix(s)}
        for row in rows:
            k = row["id"]
            if s == "mmd":
                b = (MMD / "images" / k).read_bytes()
            elif s == "oi":
                b = (CACHE / (k + ".jpg")).read_bytes()
            else:
                b = by_key[k]
            if digest(b) != row["sha256"]:
                raise ValueError("Source mismatch")
            yield s + "/" + k, b


def extract(blob):
    x = cv2.imdecode(np.frombuffer(blob, np.uint8), cv2.IMREAD_GRAYSCALE)
    factor = min(1.0, POLICY["max_side"] / max(x.shape))
    if factor < 1.0:
        x = cv2.resize(x, None, fx=factor, fy=factor, interpolation=cv2.INTER_AREA)
    detector = cv2.ORB_create(
        nfeatures=POLICY["n_keypoints"], fastThreshold=POLICY["orb_fast_threshold"]
    )
    key, desc = detector.detectAndCompute(x, None)
    if desc is None:
        desc = np.empty((0, 32), dtype="u1")
    xy = np.array([k.pt for k in key], np.float32).reshape(-1, 2)
    return xy, desc, x.shape


def build():
    if CACHE_FILE.exists():
        return
    names = []
    points = []
    descriptors = []
    sizes = []
    offsets = [0]
    with ThreadPoolExecutor(3) as pool:
        batch = []

        def finish():
            for future in batch:
                pt, d, wh = future.result()
                points.append(pt)
                descriptors.append(d)
                sizes.append(wh)
                offsets.append(offsets[-1] + len(d))
            batch.clear()

        for name, b in images():
            names.append(name)
            batch.append(pool.submit(extract, b))
            if len(batch) == 32:
                finish()
                if len(names) % 1024 == 0:
                    print("ORB inventory", len(names), flush=True)
        finish()
    out = io.BytesIO()
    np.savez(
        out,
        names=np.array(names),
        xy=np.concatenate(points),
        desc=np.concatenate(descriptors),
        sizes=np.asarray(sizes),
        offsets=np.asarray(offsets),
    )
    write_once(CACHE_FILE, out.getvalue())
    print("ORB entries, features", len(names), offsets[-1], flush=True)


def shortlist(desc, offsets):
    """Block on rare 24-bit chunks. Frequent visual words are suppressed."""
    n = len(offsets) - 1
    ids = np.repeat(np.arange(n, dtype=np.uint32), np.diff(offsets))
    votes = np.zeros((n, n), dtype="u2")
    for p in range(0, 30, 3):
        code = (
            desc[:, p].astype("u4")
            + (desc[:, p + 1].astype("u4") << 8)
            + (desc[:, p + 2].astype("u4") << 16)
        )
        order = np.argsort(code, kind="stable")
        value = code[order]
        ix = ids[order]
        ix_boundary = np.flatnonzero(np.r_[True, value[1:] != value[:-1], True])
        multiplicity = np.diff(ix_boundary)
        for m in range(2, POLICY["max_bucket"] + 1):
            start = ix_boundary[:-1][multiplicity == m]
            for j in range(m - 1):
                for k in range(j + 1, m):
                    a, b = ix[start + j], ix[start + k]
                    keep = a != b
                    np.add.at(votes, (a[keep], b[keep]), 1)
    i, j = np.nonzero(np.triu((votes + votes.T) >= POLICY["shared_votes_min"], k=1))
    return list(zip(i.tolist(), j.tolist(), strict=True))


def match(x0, d0, wh0, x1, d1, wh1):
    if min(len(d0), len(d1)) < POLICY["min_weak_inliers"]:
        return 0
    bf = cv2.BFMatcher(cv2.NORM_HAMMING)
    pairs = bf.knnMatch(d0, d1, k=2)
    keep = {}
    for a, b in pairs:
        if (
            a.distance <= POLICY["hamming_max"]
            and a.distance < POLICY["ratio"] * b.distance
        ):
            keep[a.trainIdx] = min(
                keep.get(a.trainIdx, (999, 0)), (a.distance, a.queryIdx)
            )
    if len(keep) < POLICY["min_weak_inliers"]:
        return 0
    v = x1[list(keep)]
    u = x0[[p for _, p in keep.values()]]
    h, inliers = cv2.estimateAffinePartial2D(
        u,
        v,
        method=cv2.RANSAC,
        ransacReprojThreshold=POLICY["ransac_px"],
        maxIters=500,
        confidence=0.995,
    )
    if h is None or inliers is None:
        return 0
    ok = inliers.ravel().astype(bool)
    n = int(ok.sum())
    if n < POLICY["min_weak_inliers"]:
        return 0

    def coverage(x, wh):
        return float(cv2.contourArea(cv2.convexHull(x[ok])) / np.prod(wh))

    span = max(coverage(u, wh0), coverage(v, wh1))
    if n >= POLICY["min_strong_inliers"] and span >= POLICY["strong_span"]:
        return 2
    return int(span >= POLICY["weak_span"])


def run():
    build()
    with np.load(CACHE_FILE, allow_pickle=False) as z:
        names, xy, desc, sizes, offsets = [
            z[k] for k in ("names", "xy", "desc", "sizes", "offsets")
        ]
    assert (
        len(names) == len(set(names))
        and sum(k.startswith("old/") for k in names) == 848
    )
    q = shortlist(desc, offsets)
    print("Shortlist", len(q), flush=True)

    def features(i):
        sl = slice(offsets[i], offsets[i + 1])
        return xy[sl], desc[sl], sizes[i]

    def compare(pair):
        i, j = pair
        if names[i].startswith("old/") and names[j].startswith("old/"):
            return 0
        return match(*features(i), *features(j))

    related = []
    with ThreadPoolExecutor(3) as pool:
        for (i, j), level in zip(q, pool.map(compare, q), strict=True):
            if level:
                related.append((str(names[i]), str(names[j]), level))
    write_once(
        RESULT,
        encode(
            {
                "policy": POLICY,
                "cache_sha256": sha(CACHE_FILE),
                "shortlisted": len(q),
                "pairs": related,
            }
        ),
    )
    print(
        "ORB edges total and strong",
        len(related),
        sum(p[2] == 2 for p in related),
        flush=True,
    )


if __name__ == "__main__":
    run()
