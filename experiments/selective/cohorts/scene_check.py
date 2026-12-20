"""Exploratory main-only near-scene sensitivity. No fitting or ID changes."""

import json
from hashlib import sha256

import cv2
import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components

from . import panels
from .near import THUMB, hashes


def components(keys, edges):
    if len(edges):
        i, j = edges.T
        a = coo_matrix((np.ones(len(edges)), (i, j)), shape=(len(keys), len(keys)))
        n, labels = connected_components(a, directed=False)
    else:
        labels = np.arange(len(keys))
        n = len(keys)
    counts = np.bincount(labels)
    return {
        "n_images": len(keys),
        "n_blocks": int(n),
        "blocks_n_gt1": int(np.sum(counts > 1)),
        "images_in_blocks_gt1": int(counts[counts > 1].sum()),
        "max_block": int(counts.max()),
        "uniquely_sorted_ids_sha256": sha256(
            json.dumps(keys, separators=(",", ":")).encode()
        ).hexdigest(),
        "block_ids_in_sorted_key_order": labels.tolist(),
    }


def candidate_edges(threshold):
    rows = []
    keys = {}
    domains = []
    for s in panels.SPLITS:
        data = {}
        for k, bgr in panels.images(s):
            y = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
            data[k] = cv2.resize(y, (THUMB, THUMB), interpolation=cv2.INTER_AREA)
        keys[s] = sorted(data)
        rows.extend([data[k] for k in keys[s]])
        domains.extend([s] * len(data))
    x = np.array(rows)

    def norm(a):
        z = a.reshape(len(a), -1).astype("f")
        z -= z.mean(1, keepdims=True)
        return z / np.linalg.norm(z, axis=1, keepdims=True).clip(1.0e-8)

    ph, dh = np.array([hashes(t) for t in x], dtype="u8").T
    z = norm(x)
    best = np.zeros((len(z), len(z)), dtype="f")
    relaxed = np.zeros_like(best, dtype=bool)
    for a in [x, x[:, :, ::-1]]:
        b = norm(a)
        p, d = np.array([hashes(t) for t in a], dtype="u8").T
        for i in range(0, len(a), 128):
            sl = slice(i, i + 128)
            corr = b[sl] @ z.T
            near = (np.bitwise_count(p[sl, None] ^ ph[None]) <= threshold["phash"]) | (
                np.bitwise_count(d[sl, None] ^ dh[None]) <= threshold["dhash"]
            )
            relaxed[sl] |= (near & (corr >= threshold["shortlist_corr"])) | (
                corr >= threshold["direct_corr"]
            )
            best[sl] = np.maximum(best[sl], corr)
    relaxed |= relaxed.T
    best = np.maximum(best, best.T)
    edges = np.argwhere(np.triu(relaxed, k=1))
    similarities = best[edges[:, 0], edges[:, 1]]
    groups = {}
    start = 0
    for s in panels.SPLITS:
        n = len(keys[s])
        scope = (edges[:, 0] >= start) & (edges[:, 1] < start + n)
        groups[s] = components(keys[s], edges[scope] - start)
        if scope.any():
            groups[s]["pairwise_max_correlation"] = float(np.max(similarities[scope]))
        groups[s]["pairs"] = int(scope.sum())
        start += n
    crosses = sum(domains[i] != domains[j] for i, j in edges)
    return {
        "by_domain": groups,
        "cross_domain_pairs": int(crosses),
        "correlation_ge_0.995": int((similarities >= 0.995).sum()),
        "pairs": len(edges),
    }


def run():
    t = {"phash": 12, "dhash": 14, "shortlist_corr": 0.95, "direct_corr": 0.98}
    before = panels.sha(panels.LOCK)
    result = candidate_edges(t)
    result.update(
        {
            "purpose": "POST-LOCK stress test only. Near-scene clusters are not ground truth duplicates. Do not refilter the evaluation set.",
            "main_lock_sha256": before,
            "thresholds": t,
            "mirror": True,
        }
    )
    if panels.sha(panels.LOCK) != before:
        raise ValueError("Main cohort changed")
    (panels.OUT / "scene_sensitivity.json").write_text(
        json.dumps(result, allow_nan=False, indent=2) + "\n"
    )
    print(
        "candidate pairs",
        result["pairs"],
        "cross-panel",
        result["cross_domain_pairs"],
        "corr >= .995",
        result["correlation_ge_0.995"],
    )
    for group, report in result["by_domain"].items():
        print(
            group,
            report["n_images"],
            report["n_blocks"],
            report["max_block"],
            report["images_in_blocks_gt1"],
            report["pairs"],
        )


if __name__ == "__main__":
    run()
