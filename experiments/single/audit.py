"""Check exported heads, graph structure, actual decoded detections and bootstrap differences."""

import hashlib
import json
from zipfile import ZipFile

import numpy as np
import onnx

from dataset import decode
from experiments.frontier.paired import sample
from experiments.frontier.runtime import Session
from experiments.frontier.wider_ap import LEVELS, evaluate

from .cache import flatten, tensor
from .dataset import LOCAL, OUT, VAL, names
from .deploy import artifact
from .head import CELLS, explicit, fold, layout, load_graph


def budget(model):
    graph = onnx.ModelProto()
    graph.CopyFrom(model)
    for d, t in zip(graph.graph.input[0].type.tensor_type.shape.dim, [1, 3, 640, 640], strict=True):
        d.dim_value = t
    graph = onnx.shape_inference.infer_shapes(graph).graph
    shapes = {a.name: [d.dim_value for d in a.type.tensor_type.shape.dim] for a in graph.value_info}
    weights = {p.name: p.dims for p in graph.initializer}
    conv = [n for n in graph.node if n.op_type == "Conv"]
    cost = 0
    for node in conv:
        n, c, h, w = shapes[node.output[0]]
        # Resize can leave batch symbolic. All counts are per image.
        if n not in (0, 1) or min(c, h, w) <= 0:
            raise ValueError(node.name)
        cost += int(np.prod(weights[node.input[1]])) * h * w
    return {
        "nodes": len(graph.node),
        "conv_layers": len(conv),
        "conv_mac": cost,
        "initializer_elements": int(sum(np.prod(d) for d in weights.values())),
        "file_bytes": len(model.SerializeToString()),
    }


def verify_graph(source, deployed):
    heads, _ = layout(source)
    allowed = {name for head in heads for pair in head[:2] for name in pair}
    stripped = onnx.ModelProto()
    stripped.CopyFrom(deployed)
    changed = []
    for a, b in zip(source.graph.initializer, stripped.graph.initializer, strict=True):
        if a != b:
            if (
                a.name not in allowed
                or a.name != b.name
                or a.dims != b.dims
                or a.data_type != b.data_type
            ):
                raise ValueError("Changed protected tensor " + a.name)
            changed.append(a.name)
            b.CopyFrom(a)
    if source.SerializeToString() != stripped.SerializeToString() or budget(source) != budget(deployed):
        raise ValueError("Graph or budget changed")
    return changed


def numerical(key, tag, op, coreml, count):
    base = Session(key, 640, coreml)
    new = Session(key, 640, coreml, file=artifact(key, tag))
    _, scales = layout(load_graph(key))
    errors = []
    with ZipFile(VAL) as z:
        for name in names("val")[:count]:
            x, _ = tensor(decode(z.read("WIDER_val/images/" + name)))
            y = explicit(flatten(base.run(x)), CELLS, scales, op)
            errors.append(np.abs(flatten(new.run(x)) - y))
    err = np.vstack(errors)
    if not np.isfinite(err).all():
        raise ValueError("Nonfinite output")
    return {
        name: {"mae": float(e.mean()), "max": float(e.max())}
        for name, e in [
            ("score", err[:, :2]),
            ("distance_stride_units", err[:, 2:10]),
            ("landmarks", err[:, 10:]),
        ]
    }


def paired(original, candidate):
    draws = np.random.default_rng(7043).multinomial(61, np.ones(61) / 61, 2000)
    weights = np.vstack([np.ones((1, 61)), draws])
    result = []
    for pred in (original, candidate):
        ap = evaluate(pred)
        values = sample(pred, weights)
        np.testing.assert_allclose(values[0], [ap[k] for k in LEVELS], atol=1.0e-9, rtol=0)
        result.append(values)
    delta = (result[1] - result[0]) * 100
    ci = np.percentile(delta[1:], [2.5, 97.5], axis=0)
    return {
        k: {
            "control": float(result[0][0, i]),
            "deployed": float(result[1][0, i]),
            "pp": float(delta[0, i]),
            "ci95_pp": ci[:, i].tolist(),
        }
        for i, k in enumerate(LEVELS)
    }


def audit(key, tag="folded", arm="selected"):
    prefix = key if tag == "folded" else f"{key}_{tag}"
    src = load_graph(key)
    raw = artifact(key, tag).read_bytes()
    digest = hashlib.sha256(raw).hexdigest()
    model = onnx.load_from_string(raw)
    changed = verify_graph(src, model)
    with np.load(LOCAL / f"{prefix}_maps.npz") as f:
        op = f[arm]
        checked = []
        for label in f.files:
            verify_graph(src, fold(key, f[label]))
            checked.append(label)
    if fold(key, op).SerializeToString() != raw:
        raise ValueError("Wrong export")
    with np.load(LOCAL / f"{key}_{tag}_val.npz") as f:
        if f["digest"].item() != digest:
            raise ValueError("Predictions from a different model")
        candidate = {k: f[k] for k in f.files if k != "digest"}
    with np.load(LOCAL / f"{prefix}_replay/original.npz") as f:
        control = dict(f)
    report = paired(control, candidate)
    replay = json.loads((OUT / f"{prefix}_ablation.json").read_text())[arm]["ap"]
    for k, item in report.items():
        item["deployed_minus_replay_pp"] = 100 * (item["deployed"] - replay[k])
    res = {
        "sha256": digest,
        "original_budget": budget(src),
        "deployed_budget": budget(model),
        "changed_only": changed,
        "verified_arms": checked,
        "images": len(candidate),
        "total_detections": [sum(map(len, db.values())) for db in (control, candidate)],
        "metrics": report,
        "hard_lower_bound_positive": bool(report["hard"]["ci95_pp"][0] > 0),
        "all_point_estimates_improved": all(r["pp"] > 0 for r in report.values()),
        "first_8_images": {
            backend: numerical(key, tag, op, backend == "coreml", 8) for backend in ("cpu", "coreml")
        },
    }
    (OUT / f"{key}_{tag}.json").write_text(json.dumps(res, indent=2) + "\n")
    print(key, tag, report, res["first_8_images"], flush=True)


if __name__ == "__main__":
    from .deploy import options

    args = options()
    for key in args.keys:
        audit(key, args.tag)
