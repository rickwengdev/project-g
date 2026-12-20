"""CPU integration checks on real development images, plus independent MAC accounting."""

import json
from unittest.mock import patch

import numpy as np
import onnx
import onnxruntime as ort

from experiments.direction import rivals
from experiments.direction.base import digest
from experiments.single.audit import budget

from .capture import sparse
from .common import ORIG, OUT, PANELS, ROOT, detector, images, prepare
from .reduce import LIMIT, fuse
from .replay import predict
from .select import check_cut


def cpu_check():
    path = ROOT / "candidate.onnx"
    delta = np.load(ROOT / "selected.npy")
    check_cut(delta)
    models = {"original": ORIG, "pruned": ROOT / "pruned.onnx", "candidate": path}
    counts = {}
    for name, artifact in models.items():
        with patch.object(rivals, "file", return_value=artifact):
            measure = rivals.count("yolo5m")
        measure["sha256"] = digest(artifact)
        counts[name] = measure
        if name != "original":
            assert measure["conv_mac"] == budget(onnx.load(artifact))["conv_mac"] <= LIMIT
    source = detector(ORIG, False)
    pruned = detector(models["pruned"], False)
    candidate = detector(path, False)
    cfg = ort.SessionOptions()
    cfg.intra_op_num_threads = 1
    fused = ort.InferenceSession(
        fuse(onnx.load(ORIG)).SerializeToString(), cfg, providers=["CPUExecutionProvider"]
    )
    rows = []
    for domain in PANELS:
        for _, img in images(domain, "dev", 4):
            blob, scale = prepare(img)
            orig = source.net.run(blob)
            merged = fused.run(None, {"images": blob})
            slim = pruned.net.run(blob)
            result = candidate.net.run(blob)
            np.testing.assert_array_equal(
                predict(scale, sparse(result)), candidate(img)[:, [0, 1, 2, 3, -1]]
            )
            errors = []
            for l, (a, b, c, d) in enumerate(zip(orig, merged, slim, result, strict=True)):
                np.testing.assert_allclose(a, b, rtol=0, atol=1e-4)
                if l < 2:
                    np.testing.assert_allclose(b, c, rtol=0, atol=1e-4)
                z = c[0].transpose(1, 2, 0, 3).reshape(-1, 18)
                expected = z + z @ delta[l, :18] + delta[l, 18]
                actual = d[0].transpose(1, 2, 0, 3).reshape(-1, 18)
                np.testing.assert_allclose(expected, actual, rtol=0, atol=1e-4)
                errors.append(
                    [np.abs(a - b).max(), np.abs(b - c).max(), np.abs(expected - actual).max()]
                )
            rows.append(errors)
    return {
        "models": counts,
        "cpu_images": len(rows),
        "max_abs_raw_logits_P3_P4_P5": {
            label: np.max(rows, axis=0)[:, i].tolist()
            for i, label in enumerate(("fusion", "pruning", "head_fold"))
        },
        "cpu_candidate_sparse_decode_bitwise_equal": True,
    }


if __name__ == "__main__":
    measurements = cpu_check()
    print(measurements, flush=True)
    (OUT / "checks.json").write_text(json.dumps(measurements, indent=2) + "\n")
