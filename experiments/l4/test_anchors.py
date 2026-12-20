"""Analytic checks plus an optional two-image, development-only graph audit."""

import argparse
import json
import tempfile
import unittest
from pathlib import Path

import numpy as np
import onnx
from scipy.special import expit, logit

from experiments.budget.study import inspect
from experiments.budget.yolo.common import images
from experiments.direction.rivals import candidates

from . import anchors as a

THETA = np.array(
    [
        [0.008, -0.01, 0.012, -0.005, -0.06],
        [-0.012, 0.006, -0.045, 0.013, -0.03],
        [0.024, -0.005, 0.016, 0.024, -0.045],
    ]
)
ZERO = np.zeros((3, 5))
CONTRACT = "https://github.com/mobilint/mblt-model-arxiv/blob/5cc9c55c4085e53d954c54afca84b1cc6be6f9ba/models/face_detection"


def exact(key, t, z):
    """Inverse of the anchored decoder in the valid local neighborhood."""
    v = expit(z)
    box = v.copy()
    box[:, :, :2] += (
        t[:, None, :2]
        * (2 * v[:, :, 2:4]) ** 2
        * a.anchors_for(key)
        / (2 * a.SCALE[:, None, None])
    )
    box[:, :, 2:4] *= np.exp(t[:, None, 2:4] / 2)
    return logit(box)


class Anchors(unittest.TestCase):
    def test_jacobian_and_intercept(self):
        for key in ("y5p", "y7s"):
            gain, bias, cross = a.tangent(THETA, key)
            f0 = np.zeros((3, 3, 4))
            np.testing.assert_allclose(
                exact(key, THETA, f0), bias[:, :, :4], atol=1e-12
            )
            for col in range(4):
                step = f0.copy()
                step[:, :, col] = 1.0e-6
                fd = (exact(key, THETA, step) - exact(key, THETA, -step)) / 2.0e-6
                analytic = f0.copy()
                analytic[:, :, col] = gain[:, :, col]
                if col >= 2:
                    analytic[:, :, col - 2] = cross[:, :, col - 2]
                np.testing.assert_allclose(fd, analytic, rtol=1.0e-8, atol=1.0e-9)

    def test_floor_and_product_scores(self):
        rng = np.random.default_rng(1703)
        z = np.r_[np.linspace(-15, 15, 20000), a.FLOOR, a.POINT, a.POINT - 1.0e-5]
        cls = expit(rng.uniform(-1, 18, len(z)))
        for rho in [-0.1, 0.0, 0.1]:
            moved = z + rho * (z - a.POINT)
            self.assertFalse(np.any(expit(moved[z <= a.FLOOR]) > 0.05))
            self.assertEqual(moved[-2], a.POINT)
            if rho <= 0:
                self.assertFalse(
                    np.any((expit(z) * cls <= 0.05) & (expit(moved) * cls > 0.05))
                )

    def test_identity_and_order(self):
        rng = np.random.default_rng(193)
        heads = [
            rng.normal(-2.0, 2.0, (1, 3, n, n, 6)).astype("f") for n in [80, 40, 20]
        ]
        rows = a._pack((0.8, 12, 30), heads)
        ref = candidates(heads)
        ref[:, :2] -= 0.5 * ref[:, 2:4]
        ref[:, :2] -= (12, 30)
        ref[:, :4] /= 0.8
        result = a.replay("y5p", rows, ZERO)
        np.testing.assert_array_equal(result[:, :5], ref)
        self.assertTrue((np.diff(result[:, 5]) >= 0).all())
        self.assertEqual(a.replay("y5p", rows[:0], ZERO).shape, (0, 6))

    def test_clip_guards(self):
        for i, val in [(0, 0.1), (1, 0.08), (2, 2.0), (3, np.inf), (4, -1)]:
            x = ZERO.copy()
            x[2, i] = val
            with self.assertRaises(ValueError):
                a.tangent(x)
        with self.assertRaises(KeyError):
            a.fit_cache("dev")

    def test_cache_conversion(self):
        rng = np.random.default_rng(1)
        heads = [
            rng.normal(-5.0, 0.7, (1, 3, n, n, 6)).astype("f") for n in [80, 40, 20]
        ]
        from experiments.budget.yolo.capture import sparse

        np.testing.assert_array_equal(
            a._pack((0.76, 0, 11), heads), a._pack((0.76, 0, 11), sparse(heads))
        )


def audit(coreml=False):
    imgs = [next(images(d, "dev", 1))[1] for d in ("wider", "ufdd")]
    out = {}
    with tempfile.TemporaryDirectory(dir=a.ROOT) as tmp:
        for k, path in a.models().items():
            dest = Path(tmp) / f"{k}.onnx"
            a.compile_model(k, ZERO, dest)
            if a._sha(dest) != a._sha(path):
                raise ValueError(f"Zero fold differs from original {k}")
            a.compile_model(k, THETA, dest)
            before_mac = inspect(path)["conv_mac"]
            after_mac = inspect(dest)["conv_mac"]
            src, folded = onnx.load(path), onnx.load(dest)
            if src.graph.node != folded.graph.node or before_mac != after_mac:
                raise ValueError(f"Graph changed for {k}")
            changed = []
            for v, w in zip(
                src.graph.initializer, folded.graph.initializer, strict=True
            ):
                if v != w:
                    if (
                        v.name != w.name
                        or v.dims != w.dims
                        or v.data_type != w.data_type
                    ):
                        raise ValueError(f"Tensor schema changed for {k}")
                    changed.append(v.name)
            rec = {
                "sha256": a._sha(path),
                "test_fold_sha256": a._sha(dest),
                "changed": changed,
                "conv_mac": before_mac,
                "nodes": len(src.graph.node),
            }
            if k in a.UPSTREAM:
                rec["source"] = a.source_url(k)
                rec["contract"] = (
                    CONTRACT + "/YOLOv" + a.UPSTREAM[k][0] + "_face/model_contract.json"
                )
            else:
                rec["source"] = (
                    "Project G pre-existing YOLOv5m pruned derivative, same lineage as yolo5m"
                )
            del src, folded
            base = a.capture(k, coreml)
            source = [base(x) for x in imgs]
            del base
            direct = a.capture(k, coreml, dest)
            err = np.zeros(6)
            total = 0
            by_level = np.zeros(3, int)
            for cached, img in zip(source, imgs, strict=True):
                before = a.replay(k, cached, THETA)
                after = a.replay(k, direct(img), ZERO)
                if before.shape != after.shape or not np.isfinite(after).all():
                    raise ValueError(f"Different accepted count or invalid logits {k}")
                total += len(before)
                by_level += np.bincount(before[:, 5].astype(int), minlength=3)
                err = np.maximum(err, np.abs(before - after).max(axis=0, initial=0))
            if err[:4].max() > 0.02 or err[4] > 2.0e-5 or err[5] > 0:
                raise ValueError(f"Fold differs from replay {k}: {err}")
            del direct
            print(k, total, err, flush=True)
            rec.update(
                accepted=total,
                accepted_by_level=by_level.tolist(),
                max_errors_xywh_score_level=err.tolist(),
            )
            out[k] = rec
    report = {
        "test_theta": THETA.tolist(),
        "inputs": "First image of previous WIDER train dev and first image of previous UFDD dev. No fitting or external test access.",
        "coreml": coreml,
        "models": out,
    }
    a.REPORT.mkdir(exist_ok=True, parents=True)
    (a.REPORT / ("coreml.json" if coreml else "cpu.json")).write_text(
        json.dumps(report, indent=2, allow_nan=False) + "\n"
    )


def projection():
    """Measure approximation error against the ideal transform on source fit only.

    Unlike numerical fold error, this discrepancy cannot be fixed by changing
    deployment precision. Use the same original-objectness proposal IDs.
    """
    source = a.REPORT.parent / "training.json"
    t = np.array(json.loads(source.read_text())["rules"]["zero"]["theta"])
    gain, bias, cross = a.tangent(t)
    data = {}
    for domain in ("wider", "ufdd"):
        raw = np.concatenate(list(a.fit_cache(domain).values()))
        raw = raw[np.prod(expit(raw[:, 11:13]), axis=1) > 0.05]
        l = raw[:, 0].astype(int)
        idx = raw[:, 1].astype(int)
        z = raw[:, 7:11].astype("d")
        corr = gain[l, idx, :4] * z + bias[l, idx, :4]
        corr[:, :2] += cross[l, idx] * z[:, 2:4]
        v = expit(z)
        w = expit(corr)
        wh = (2 * v[:, 2:]) ** 2 * a.ANCHORS[l, idx]
        center = 2 * a.SCALE[l, None] * (w[:, :2] - v[:, :2]) / wh
        change = np.column_stack([center, 2 * np.log(w[:, 2:] / v[:, 2:])])
        err = np.abs(change - t[l, :4])
        levels = {}
        for i in range(3):
            part = err[l == i]
            levels[str(i)] = {
                "count": len(part),
                "mean": part.mean(0).tolist(),
                "median": np.median(part, axis=0).tolist(),
                "p95": np.quantile(part, 0.95, axis=0).tolist(),
            }
        data[domain] = levels
    out = {
        "summary": "Ideal operator minus its anchor logit tangent, absolute errors in normalized center shift and log-size units (dx,dy,dw,dh). Same .05 proposal IDs, pre-NMS on pruned YOLOv5m source fit. No target weights or labels.",
        "training_sha256": a._sha(source),
        "theta": t.tolist(),
        "fit": data,
    }
    (a.REPORT / "projection.json").write_text(
        json.dumps(out, indent=2, allow_nan=False) + "\n"
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--audit", choices=["cpu", "coreml", "projection"])
    args = parser.parse_args()
    if args.audit == "projection":
        projection()
    elif args.audit:
        audit(args.audit == "coreml")
    else:
        unittest.main()
