"""Dev-only paired analysis and CPU smoke test without reading an image."""

import argparse
import hashlib
import json

import numpy as np
import onnxruntime as ort
from onnx.numpy_helper import to_array

from experiments.budget.yolo.reduce import tensors
from experiments.budget.yolo.select import fold
from experiments.direction.base import digest
from experiments.direction.metrics import external_sample
from experiments.single.audit import budget

from .replay import BASE, EMPTY, OUT, PANELS, PRIOR, ROOT, Panel, compose


def paired(domain, gate):
    p = Panel(domain, "dev")
    p.evaluate(gate, False, verify=True)
    keys = {k: k if domain == "ufdd" else k.split("/")[0] for k in p.gt}
    clusters = sorted(set(keys.values()))
    group = {k: clusters.index(v) for k, v in keys.items()}
    n = len(clusters)
    rng = np.random.default_rng(608230)
    weights = np.vstack((np.ones(n), rng.multinomial(n, np.full(n, 1 / n), 2000)))

    def measure(g, fixed):
        preds = {k: b for k, b, _ in p.decoded(p.score(g), fixed)}
        return external_sample(preds, p.gt, group, weights)

    base = measure(EMPTY, False)
    result = {}
    for mode in ("fixed", "decoded"):
        d = 100 * (measure(gate, mode == "fixed") - base)
        result[mode] = {
            "pp": d[0].tolist(),
            "descriptive_ci95_pp": np.quantile(d[1:], [0.025, 0.975], axis=0).tolist(),
        }
    return result


def materialize(delta):
    original = fold(BASE)
    candidate = fold(delta)
    reference = tensors(original)
    for name, w in tensors(candidate).items():
        if w != reference[name]:
            assert name.startswith("model.23.m.")
            allowed = np.arange(18) % 6 != 5
            np.testing.assert_array_equal(to_array(w)[allowed], to_array(reference[name])[allowed])
    opts = ort.SessionOptions()
    opts.intra_op_num_threads = 1

    def execute(model):
        session = ort.InferenceSession(
            model.SerializeToString(), opts, providers=["CPUExecutionProvider"]
        )
        return session.run(None, {"images": np.zeros((1, 3, 640, 640), "f")})

    a = execute(original)
    b = execute(candidate)
    for old, new in zip(a, b, strict=True):
        assert np.isfinite(new).all()
        np.testing.assert_allclose(old[..., :5], new[..., :5], atol=1e-5, rtol=0)
    return candidate


def run(rebuild):
    meta = OUT / "recipe.json"
    if rebuild:
        recipe = json.loads(meta.read_text())
        assert recipe["pruned_sha256"] == digest(PRIOR / "pruned.onnx")
        op = np.array(recipe["delta"], "f")
    else:
        table = json.loads((OUT / "development.json").read_text())
        winner = table["winner"]
        if not winner:
            raise ValueError("No eligible geometry-preserving gate")
        gate = np.load(ROOT / "chosen.npy")
        op = compose(gate)
        tests = {k: paired(k, gate) for k in PANELS}
        print(winner, tests, flush=True)
        (OUT / "paired.json").write_text(json.dumps(tests, indent=2) + "\n")
    model = materialize(op)
    raw = model.SerializeToString()
    sha = hashlib.sha256(raw).hexdigest()
    if rebuild:
        if recipe["sha256"] != sha:
            raise ValueError("Reconstruction mismatch")
    else:
        recipe = {
            "name": winner,
            "sha256": sha,
            "pruned_sha256": digest(PRIOR / "pruned.onnx"),
            "delta": op.tolist(),
            "budget": budget(model),
            "cpu_zero_tensor_finite": True,
        }
        meta.write_text(json.dumps(recipe, indent=2) + "\n")
    dest = ROOT / "research.onnx"
    if not dest.exists():
        dest.write_bytes(raw)
    assert digest(dest) == sha
    print(sha, budget(model), flush=True)


if __name__ == "__main__":
    args = argparse.ArgumentParser()
    args.add_argument("--rebuild", action="store_true")
    run(args.parse_args().rebuild)
