"""Measure geometric projection error without using labels or adapting any model.

This is a diagnostic on an already public prediction cache. It distinguishes
the approximation to the requested geometry from graph folding round-off.
"""

import json

import numpy as np
from scipy.special import expit

from . import yv2
from .audit import OUT, digest
from .public import raw_file, report_path
from .test_adapters import THETA


def diagnostic(rows, theta):
    lev = rows[:, 5].astype(int)
    anc = rows[:, 6].astype(int)
    anchors = yv2.ANCHORS[lev, anc].astype("d")
    strides = yv2.STRIDES[lev, None].astype("d")
    logits = rows[:, 12:].astype("d")
    t = theta[lev]
    dec = expit(logits)
    nominal = (2 * dec[:, 2:4]) ** 2 * anchors
    # Work in grid-relative coordinates. This cancels the image's padding,
    # scaling and grid location and avoids loss of precision for tiny faces.
    target = 2 * dec[:, :2] + nominal / strides * t[:, :2]
    size = nominal * np.exp(t[:, 2:4])
    center_ok = (target > 0) & (target < 2)
    size_ok = size < 4 * anchors
    matrix, offset = yv2._affine(theta.tobytes())
    pred = expit(np.einsum("nij,nj->ni", matrix[lev, anc], logits) + offset[lev, anc])
    center_error = (2 * pred[:, :2] - target) * strides / nominal
    size_error = np.log((2 * pred[:, 2:4]) ** 2 * anchors / size)
    err = np.column_stack([center_error, size_error])
    if not np.isfinite(err).all():
        raise ValueError("Nonfinite projection")
    return err, np.column_stack([~center_ok, ~size_ok])


def summarize(err, outside):
    return {
        "proposals": len(err),
        "outside_decoder_support": int(outside.any(1).sum()),
        "bias": err.mean(0).tolist(),
        "mae": np.abs(err).mean(0).tolist(),
        "p95_absolute": np.quantile(np.abs(err), 0.95, axis=0).tolist(),
        "p99_absolute": np.quantile(np.abs(err), 0.99, axis=0).tolist(),
    }


def run():
    source = raw_file("yv2")
    sha = digest(source)
    spec = json.loads(report_path("yv2").read_text())
    if sha != spec["raw_sha256"]:
        raise ValueError("Unexpected public prediction cache")
    with np.load(source, allow_pickle=False) as cache:
        raw = cache["raw"]
        if cache["counts"].sum() != len(raw) or raw.shape[1] != 18:
            raise ValueError("Invalid cache")
    a = raw[raw[:, 4] > yv2.LOW]
    del raw
    if len(a) != spec["nominal"]["uncapped"]:
        raise ValueError("Candidate mismatch")
    t = THETA.copy()
    t[:, 4] = 0
    err, outside = zip(*(diagnostic(r, t) for r in np.array_split(a, 32)), strict=True)
    err = np.concatenate(err)
    outside = np.concatenate(outside)
    out = {
        "scope": "Public proposals before top-k and NMS. No labels, no fit. Stress-test theta only.",
        "columns": ["center_x / original_w", "center_y / original_h", "log_w", "log_h"],
        "definition": "Projected minus requested transform, in float64 logit space.",
        "theta": t.tolist(),
        "raw_sha256": sha,
        "summary": summarize(err, outside),
        "by_stride": {},
    }
    for i, stride in enumerate(yv2.STRIDES):
        mask = a[:, 5] == i
        out["by_stride"][str(int(stride))] = summarize(err[mask], outside[mask])
    (OUT / "projection.json").write_text(
        json.dumps(out, indent=2, allow_nan=False) + "\n"
    )
    print(out["summary"])


if __name__ == "__main__":
    run()
