"""Fold landmark selection and prune the terminal P5 bottleneck using fit-only moments."""

import json

import numpy as np
import onnx
import onnxruntime as ort
from onnx.numpy_helper import from_array, to_array
from scipy.special import expit

from experiments.direction.base import digest
from experiments.single.audit import budget

from .common import ORIG, OUT, PANELS, ROOT, images, prepare

P5 = "/model.22/Concat_output_0"
PRODUCER = "model.22.m.1.cv2.conv."
MIXER = "model.22.cv3.conv."
SELECTOR = "model.23.face_select.0.weight"
LIMIT = 24_000_000_000
FIT_COUNT = 96
DROP = 18


def tensors(model):
    return {v.name: v for v in model.graph.initializer}


def set_tensor(params, name, value):
    params[name].CopyFrom(from_array(np.asarray(value, dtype="f"), name))


def fuse(model):
    """Eliminate 30 unused landmark outputs per level and three 18-by-48 pointwise maps."""
    graph = model.graph
    p = tensors(model)
    selector = to_array(p[SELECTOR])[:, :, 0, 0]
    output_rows = (16 * np.arange(3)[:, None] + [0, 1, 2, 3, 4, 15]).ravel()
    np.testing.assert_array_equal(selector, np.eye(48)[output_rows])
    nodes = {n.name: n for n in graph.node}
    for i in range(3):
        source = nodes[f"/model.23/m.{i}/Conv"]
        pick = nodes[f"/model.23/face_select.{i}/Conv"]
        assert pick.input[0] == source.output[0] and pick.input[1] == f"model.23.face_select.{i}.weight"
        for name in source.input[1:]:
            a = to_array(p[name])
            set_tensor(p, name, np.tensordot(selector, a, axes=1))
        source.output[0] = pick.output[0]
        graph.node.remove(pick)
    for n in list(graph.node):
        if n.op_type == "Identity" and n.input[0] == SELECTOR:
            graph.node.remove(n)
    graph.initializer.remove(p[SELECTOR])
    del graph.value_info[:]
    onnx.checker.check_model(model, full_check=True)
    return model


def moments(model):
    # This diagnostic output exists only in the disposable CPU graph.
    model.graph.output.append(
        onnx.helper.make_tensor_value_info(P5, onnx.TensorProto.FLOAT, [1, 768, 20, 20])
    )
    opts = ort.SessionOptions()
    opts.intra_op_num_threads = 2
    session = ort.InferenceSession(model.SerializeToString(), opts, providers=["CPUExecutionProvider"])
    del model.graph.output[-1]
    gram = np.zeros((769, 769), "d")
    samples = []
    for domain in PANELS:
        for i, (_, img) in enumerate(images(domain, "fit", FIT_COUNT)):
            blob, _ = prepare(img)
            raw, hidden = session.run(["output2", P5], {"images": blob})
            values = hidden[0].reshape(768, -1).T
            s = expit(raw[0, :, :, :, 4]).max(0).ravel()
            # Background still matters. Give likely detections more weight in the solve.
            aug = np.column_stack((values, np.ones(len(s))))
            gram += aug.T @ (aug * (1 + 16 * s[:, None]))
            samples.append(values[np.argsort(-s, kind="stable")[:8]].copy())
            if i % 32 == 0:
                print(domain, i, flush=True)
    return gram / gram[-1, -1], np.vstack(samples).astype("d")


def deletion(model, gram, hot):
    p = {name: to_array(v).astype("d") for name, v in tensors(model).items()}
    mix = p[MIXER + "weight"][:, :, 0, 0]
    head = p["model.23.m.2.weight"][:, :, 0, 0]
    # Jacobian of the 18 raw logits at likely detections w.r.t. the pre-SiLU features.
    z = hot @ mix.T + p[MIXER + "bias"]
    sigmoid = expit(z)
    derivative = sigmoid * (1 + z * (1 - sigmoid))
    response = (derivative.T @ derivative / len(hot)) * (head.T @ head)
    # A tiny penalty on pre-activation drift keeps the linearisation local.
    response += np.eye(len(response)) * 1e-4
    gram = gram.copy()
    gram[np.arange(768), np.arange(768)] += 1e-4 * np.diag(gram)[:768] + 1e-10
    # Each elimination uses the current conditional covariance and propagated weights.
    active = np.arange(769)
    precision = np.linalg.inv(gram)
    augmented = np.column_stack((mix, p[MIXER + "bias"]))
    importance = augmented.T @ response @ augmented
    removed = []
    for _ in range(DROP):
        saliency = np.diag(importance) / np.diag(precision)
        i = np.argmin(np.where(active < 384, saliency, np.inf))
        keep = np.arange(len(active)) != i
        removed.append(int(active[i]))
        coeff = -precision[i, keep] / precision[i, i]
        importance = (
            importance[keep][:, keep]
            + np.outer(coeff, importance[i, keep])
            + np.outer(importance[keep, i], coeff)
            + importance[i, i] * np.outer(coeff, coeff)
        )
        precision = precision[keep][:, keep] + np.outer(coeff, precision[i, keep])
        active = active[keep]
    # Recompute in one solve to avoid accumulating rank-one roundoff.
    redistribute = np.linalg.solve(gram[active][:, active], gram[active][:, removed])
    fit = augmented[:, active] + augmented[:, removed] @ redistribute.T
    return removed, fit


def prune(model, removed, fit):
    p = tensors(model)
    for suffix in ("weight", "bias"):
        name = PRODUCER + suffix
        set_tensor(p, name, np.delete(to_array(p[name]), removed, axis=0))
    set_tensor(p, MIXER + "weight", fit[:, :-1, None, None])
    set_tensor(p, MIXER + "bias", fit[:, -1])
    onnx.checker.check_model(model, full_check=True)
    return model


def main():
    OUT.mkdir(exist_ok=True, parents=True)
    ROOT.mkdir(exist_ok=True, parents=True)
    m = fuse(onnx.load(ORIG))
    print("folded", budget(m), flush=True)
    gram, hot = moments(m)
    np.savez(ROOT / "moments.npz", gram=gram, hot=hot)
    removed, fit = deletion(m, gram, hot)
    np.savez(ROOT / "surgery.npz", removed=removed, fit=fit)
    info = {
        "input_sha256": digest(ORIG),
        "folded": budget(m),
        "fit_images_per_panel": FIT_COUNT,
        "removed": removed,
    }
    m = prune(m, removed, fit)
    info["reduced"] = budget(m)
    assert info["reduced"]["conv_mac"] <= LIMIT
    path = ROOT / "pruned.onnx"
    onnx.save(m, path)
    info["sha256"] = digest(path)
    (OUT / "structure.json").write_text(json.dumps(info, indent=2) + "\n")
    print(info, flush=True)


if __name__ == "__main__":
    main()
