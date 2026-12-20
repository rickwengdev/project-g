"""Local CPU validation with synthetic inputs only. Never invoke Colab or open a photo."""

from __future__ import annotations

import json
from tempfile import TemporaryDirectory
from unittest.mock import patch

import cv2
import numpy as np
import onnxruntime as ort

from engine import letterbox
from experiments.frontier.runtime import Session
from experiments.frontier.wider_ap import annotations, evaluate
from experiments.l4.common import finish
from experiments.selective.models import capture, replay

from . import catalog, results
from . import pg_metrics as metrics
from . import pg_models as models
from . import pg_worker as worker


def must_reject(fn):
    try:
        fn()
    except (ValueError, AssertionError):
        return
    raise AssertionError("A corrupted record was accepted")


def check_metrics():
    """All public masks, synthetic scores and perturbed public boxes. No image files."""
    gt = annotations()
    keys = list(gt)
    rng = np.random.default_rng(8411)
    rows = []
    for i, (b, _) in enumerate(gt.values()):
        if not len(b) or i % 31 == 0:
            rows.append(np.empty((0, 5), "f"))
            continue
        q = np.column_stack([b[:6], rng.uniform(0.08, 0.96, len(b[:6]))]).astype("f")
        q[:, :2] += q[:, 2:4] * rng.uniform(-0.25, 0.25, (len(q), 2))
        r = np.vstack([q, [*q[0, :4], 0.07], [9, 7, 11, 39, 0.051]]).astype("f")
        rows.append(r[np.argsort(-r[:, 4], kind="stable")])
    totals = np.stack([mask.sum(0) for _, mask in gt.values()]).astype("u2")
    data, trace = metrics.evidence(rows, list(gt.values()), list(map(len, rows)), True)
    compact = metrics.unpack(metrics.pack(data), True)
    summary = metrics.summarize(compact, totals)
    results.check_full(compact, keys, {"prediction_sha256": trace, "summary": summary})
    by_key = dict(zip(keys, rows, strict=True))
    checks = []
    for unit in ("event", "image"):
        sampler = metrics.Sampler(keys, totals, unit=unit, draws=17)
        for iou in (50, 75):
            expected = evaluate(by_key, min_iou=iou / 100)
            sample = sampler.sample(data, iou=iou, batch=7)
            np.testing.assert_allclose(
                sample[0], list(expected.values()), rtol=0, atol=1e-10
            )
            np.testing.assert_array_equal(
                sample, sampler.sample(compact, iou=iou, batch=4)
            )
            checks.append([unit, iou, len(sample) - 1])
    corrupted = {k: v.copy() for k, v in data.items()}
    corrupted["flags"][0, 0] = 8
    must_reject(lambda: metrics.validate(corrupted, totals))
    corrupted["flags"][0, 0] = data["flags"][0, 0]
    corrupted["scores"][0] = np.nan
    must_reject(lambda: metrics.validate(corrupted, totals))
    return {
        "images": len(gt),
        "order_sha256": metrics.key_hash(keys),
        "rows": len(data["scores"]),
        "ap50_75_reference_agreement": True,
        "paired_samples": checks,
        "rejected_corrupt_masks_and_scores": True,
    }


def fabricated(role):
    """Exercise every decoder, including usually empty heads on synthetic noise."""
    rng = np.random.default_rng(1719)

    def p(*shape):
        a = np.zeros(shape, "f")
        a.flat[::137] = rng.uniform(0.07, 0.8, len(a.flat[::137]))
        return a

    def b(*shape):
        return rng.uniform(0.1, 1.4, size=shape).astype("f")

    ns = (6400, 1600, 400)
    if role == "anchors":
        fields = [rng.normal(size=(1, 3, n, n, 6)).astype("f") for n in models.EDGES]
        for a in fields:
            a[..., 4] = np.where(p(*a[..., 4].shape) > 0.06, 0.3, -4)
        return fields
    if role == "dfl":
        a = b(1, 5, 8400)
        a[0, 4] = p(8400)
        return [a]
    if role == "scrfd":
        return [p(1, 2 * n, 1) for n in ns] + [b(1, 2 * n, 4) for n in ns]
    if role == "yakhyo":
        return [b(1, 16800, 4), p(1, 16800, 1), b(1, 16800, 10)]
    if role == "meituan":
        a = b(1, 8400, 16)
        a[0, :, 14] = 1
        a[0, :, 15] = p(8400)
        return [a]
    if role == "retina":
        return [b(1, 16800, 4), p(1, 16800, 2), b(1, 16800, 10)]
    if role == "yunet":
        return (
            [p(1, n, 1) for n in ns] * 2
            + [b(1, n, 4) for n in ns]
            + [b(1, n, 10) for n in ns]
        )
    raise ValueError(role)


def check_decoder(snapshot, k, entry, image):
    keyfile = catalog.variant_path(snapshot, k, "base")
    out = fabricated(entry["decoder"])
    canvas, scale = models.center(image)
    normalized = models.blob(canvas, entry["mode"], scale)
    with (
        patch.object(Session, "__init__", return_value=None),
        patch.object(Session, "run", return_value=out) as fake,
    ):
        detector = capture(k, path=keyfile, coreml=False)
        reference = replay(k, detector(image))
        np.testing.assert_array_equal(fake.call_args.args[0], normalized)
    value = models.decode(entry, out, scale)
    if not len(reference):
        raise ValueError("Empty fabricated triggers")
    np.testing.assert_array_equal(value, reference[:, :5])
    return len(reference)


def check_nms(nms):
    rng = np.random.default_rng(337)
    tested = []
    for n in (0, 1, 47, 48, 49, 750, 5000, 5001, 12000):
        boxes = rng.uniform(-80, 1180, (n, 6)).astype("f")
        boxes[:, 2:4] = rng.uniform(1, 168, (n, 2))
        boxes[:, 4] = rng.integers(6, 99, n) * 0.01
        boxes[:, 5] = rng.integers(0, 3, n)
        expected = finish(boxes)[:, :5]
        np.testing.assert_array_equal(nms(boxes[:, :5]), expected)
        tested.append(n)
    return tested


def run(keys=None):
    cv2.setNumThreads(1)
    catalog.DATA.mkdir(parents=True, exist_ok=True)
    snapshot = catalog.freeze()
    rng = np.random.default_rng(1291)
    images = [
        rng.integers(0, 256, (319, 528, 3), "u1"),
        np.zeros((342, 287, 3), "u1"),
        rng.integers(0, 256, (480, 311, 3), "u1"),
    ]
    cache, scales = zip(*(models.center(x) for x in images), strict=True)
    for im, c, q in zip(images, cache, scales, strict=True):
        native = letterbox(im, 640)
        np.testing.assert_array_equal(c, native[0])
        if q[:3] != native[1:]:
            raise ValueError("Letterbox mismatch")
    with TemporaryDirectory(dir=catalog.DATA) as tmp:
        cpp = catalog.DATA / "nms.cpp"
        cpp.write_bytes(catalog.nms_code())
        nms = models.Suppression(cpp, tmp)
        record = {
            "scope": "CPU-only synthetic arrays. Public annotations used solely for synthetic metric equivalence.",
            "protocol_sha256": models.sha(catalog.canonical(catalog.definition())),
            "freeze": catalog.LOCK,
            "ort": ort.__version__,
            "opencv": cv2.__version__,
            "postprocess_sizes": check_nms(nms),
            "metrics": check_metrics(),
            "decoders": {},
            "models": {},
        }
        print("metrics and deployment postprocessing pass", flush=True)
        frames = {}
        for k in keys or catalog.selection(snapshot):
            files = {}
            entry = catalog.patch_files(snapshot, k, files)
            role = entry["decoder"]
            if role not in record["decoders"]:
                record["decoders"][role] = check_decoder(snapshot, k, entry, images[0])
            base = models.recover(
                entry, catalog.source_path(snapshot, k), files.__getitem__
            )
            worker.validate_spec(
                {
                    "protocol": catalog.definition(),
                    "protocol_sha256": record["protocol_sha256"],
                    "models": {k: entry},
                    "order": [k],
                },
                (catalog.scoring_files() | files).__getitem__,
            )
            mode = entry["mode"]
            if mode not in frames:
                frames[mode] = worker.Frames(cache, scales, mode)
            row = {
                "family": entry["family"],
                "decoder": role,
                "input_sha256": frames[mode].fingerprint,
                "arms": {},
            }
            for a in models.active(entry):
                graph = models.physical(entry, a, base, files.__getitem__)
                rows, pre, ep = worker.collect(
                    graph, entry, frames[mode], nms, cuda=False
                )
                del graph
                ref = capture(
                    k, path=catalog.variant_path(snapshot, k, a), coreml=False
                )
                for im, p, count in zip(images, rows, pre, strict=True):
                    reference = replay(k, ref(im))
                    if len(reference) != count:
                        raise ValueError((k, a, "candidate mismatch"))
                    np.testing.assert_array_equal(p, finish(reference)[:, :5])
                del ref
                row["arms"][a] = {
                    "verified_sha256": entry[a]["sha256"],
                    "images": len(pre),
                    "before": list(pre),
                    "after": list(map(len, rows)),
                    "provider": ep["provider"],
                    "bitwise_equal": True,
                }
                if a != "base":
                    patch_bytes = files[entry[a]["patch"]]
                    modified = patch_bytes[:-1] + bytes([patch_bytes[-1] ^ 1])
                    must_reject(
                        lambda a=a, modified=modified, entry=entry, base=base: (
                            models.physical(entry, a, base, lambda _: modified)
                        )
                    )
            if k == "m6n":
                pair, payload = worker.run_pair(
                    entry,
                    catalog.source_path(snapshot, k),
                    files.__getitem__,
                    frames[mode],
                    nms,
                    [
                        (np.array([[10, 12, 21, 24]], float), np.ones((1, 3), bool))
                        for _ in images
                    ],
                    np.ones((len(images), 3), int),
                    False,
                    float("inf"),
                    False,
                )
                results.validate_pair(
                    entry,
                    pair,
                    payload.__getitem__,
                    list(range(len(images))),
                    np.ones((len(images), 3), int),
                    False,
                    cpu_test=True,
                )
                invalid = json.loads(json.dumps(pair))
                invalid["arms"]["base"]["inferences"] -= 1
                must_reject(
                    lambda entry=entry, invalid=invalid, payload=payload: (
                        results.validate_pair(
                            entry,
                            invalid,
                            payload.__getitem__,
                            list(range(len(images))),
                            np.ones((len(images), 3), int),
                            False,
                            cpu_test=True,
                        )
                    )
                )
                row["roundtrip_group_and_reject_incomplete"] = True
            record["models"][k] = row
            print("verified", k, len(row["arms"]), flush=True)
            dest = catalog.OUT / ("smoke_subset.json" if keys else "smoke.json")
            results.save(dest, record)
    return record


if __name__ == "__main__":
    run()
