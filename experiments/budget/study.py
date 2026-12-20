"""Model lock, cost audit and paired analysis for the four predeclared arms."""

import json
import sys

import numpy as np
import onnx
import onnxruntime as ort
from onnx import helper, TensorProto

from experiments.colab.controls import baseline
from experiments.direction.metrics import PROXIES, bootstrap, external_sample
from experiments.frontier.paired import sample
from experiments.frontier.wider_ap import LEVELS, annotations, cached, evaluate
from experiments.robust.data import OLD, UFDD, digest
from experiments.robust.evaluate import at_half
from experiments.single.dataset import VAL

from .panels import ground_truth
from .run import (
    ARMS,
    CACHED,
    HERE,
    LOCK,
    MODELS,
    OUT,
    PARENTS,
    PLAN,
    PROJECT,
    REFS,
    ROOT,
    SPLITS,
    paths,
)


def inspect(path):
    """Run a shape-only instrumented copy and count all Conv and MatMul MACs."""
    m = onnx.load(path, load_external_data=False)
    g = m.graph
    unsupported = {
        "Gemm",
        "ConvTranspose",
        "QLinearConv",
        "Einsum",
        "Attention",
        "If",
        "Loop",
        "Scan",
        "ConvInteger",
        "MatMulInteger",
    }
    if (
        len(g.input) != 1
        or m.functions
        or any(n.domain or n.op_type in unsupported for n in g.node)
    ):
        raise ValueError(f"Unsupported graph {path.name}")
    onnx.checker.check_model(m)
    ops = [n for n in g.node if n.op_type in ("Conv", "MatMul")]
    result = dict(
        sha256=digest(path),
        nodes=len(g.node),
        file_bytes=path.stat().st_size,
        conv_mac=0,
        matmul_mac=0,
        conv=0,
        matmul=0,
    )
    outputs = []
    for i, n in enumerate(ops):
        for j, v in enumerate([n.input[1], n.output[0]]):
            y = f"study_dim_{i}_{j}"
            g.node.append(helper.make_node("Shape", [v], [y]))
            g.output.append(helper.make_tensor_value_info(y, TensorProto.INT64, [None]))
            outputs.append(y)
    opts = ort.SessionOptions()
    opts.inter_op_num_threads = opts.intra_op_num_threads = 1
    opts.log_severity_level = 3
    sess = ort.InferenceSession(
        m.SerializeToString(), opts, providers=["CPUExecutionProvider"]
    )
    dims = sess.run(
        outputs, {sess.get_inputs()[0].name: np.zeros((1, 3, 640, 640), "f")}
    )
    for op, w, y in zip(ops, dims[::2], dims[1::2], strict=True):
        name = op.op_type.lower()
        result[name] += 1
        if name == "conv":
            if len(w) != 4 or len(y) != 4 or y[0] != 1 or w[0] != y[1]:
                raise ValueError(op.name)
            mac = w.prod() * y[2:].prod()
        else:
            mac = y.prod() * w[-2]
        result[name + "_mac"] += int(mac)
    result["total_mac"] = result["conv_mac"] + result["matmul_mac"]
    return result


def files():
    fixed = [
        HERE / f
        for f in (
            "factorial.py",
            "protocol.json",
            "panels.py",
            "run.py",
            "study.py",
            "compact.py",
            "cloud.py",
        )
    ]
    fixed += [
        HERE.parent / k
        for k in (
            "direction/rivals.py",
            "direction/metrics.py",
            "direction/verify_results.py",
            "robust/data.py",
            "robust/evaluate.py",
            "frontier/collect.py",
            "frontier/runtime.py",
            "frontier/paired.py",
            "frontier/wider_ap.py",
            "colab/controls.py",
            "colab/benchmark.py",
        )
    ]
    fixed.extend(
        PROJECT / k for k in ["silicon.py", "engine.py", "native.py", "dataset.py"]
    )
    fixed.extend(
        [
            ROOT / "audit_ufdd.json",
            ROOT / "audit_oi.json",
            UFDD,
            UFDD.parent / "annotations.zip",
            VAL,
        ]
    )
    fixed.extend((ROOT.parent / "frontier").glob("wider*val.mat"))
    fixed.extend(
        [
            OLD / "yolo5m_val.npz",
            OLD / "yolo11m_val.npz",
            ROOT.parent / "frontier/scrfd10_640.npz",
            ROOT.parent / "robust/wider_arm_motion.npz",
        ]
    )
    return {str(p.relative_to(PROJECT)): digest(p) for p in sorted(fixed)}


def freeze():
    if LOCK.exists() or any((OUT / f"{k}.json").exists() for k in SPLITS):
        raise RuntimeError("Already evaluated or frozen")
    cost = {k: inspect(p) for k, p in MODELS.items()}
    for k in ARMS:
        if not 0 < cost[k]["conv_mac"] <= PLAN["max_conv_mac"]:
            raise ValueError(k)
    for k in ["oi", "ufdd"]:
        if len(json.loads((ROOT / f"audit_{k}.json").read_text())) != 512:
            raise ValueError(k)
    if (
        cost["compact"]["sha256"]
        != json.loads((OUT / "compact.json").read_text())["onnx_sha256"]
    ):
        raise ValueError("GPU receipt mismatch")
    payload = {
        "protocol": PLAN["id"],
        "cost": cost,
        "sha256": files(),
        "resampling_seed": 482817,
        "model_parents": PARENTS,
        "note": "WIDER public predictions may be cached. External capture requires the full lock.",
    }
    with LOCK.open("x") as f:
        f.write(json.dumps(payload, indent=2) + "\n")
    print("sealed", digest(LOCK), flush=True)


def verify():
    lock = json.loads(LOCK.read_text())
    if lock["sha256"] != files() or any(
        digest(p) != lock["cost"][k]["sha256"] for k, p in MODELS.items()
    ):
        raise ValueError("Changed weights, panels or evaluator")
    return lock


def read(s, k):
    if s == "wider" and k in CACHED:
        return cached("scrfd10_640") if k == "scrfd10" else baseline(s, k)
    p, r = paths(s, k)
    if r.read_text() != digest(MODELS[k]) + " " + digest(p):
        raise ValueError("Stale capture")
    with np.load(p) as f:
        return dict(f)


def delta(v, base):
    gap = (v - base) * 100
    return dict(
        pp=float(gap[0]),
        ci95_pp=np.quantile(gap[1:], [0.025, 0.975]).tolist(),
        lower16_pp=float(np.quantile(gap[1:], 0.05 / 16)),
    )


def score(s):
    public = s == "wider"
    gt = annotations() if public else ground_truth(s)
    levels = LEVELS if public else PROXIES
    groups = {k: i for i, k in enumerate(sorted(gt))}
    w = bootstrap(61 if public else len(groups))
    report = dict(
        split=s,
        images=len(gt),
        empty=sum(not len(b) for b, _ in gt.values()),
        paired_draws=len(w) - 1,
        unit="event" if public else "image",
        results={},
        comparisons={},
    )
    values = {}
    for k in MODELS:
        pred = read(s, k)
        diag = at_half(pred, gt, not public)
        if public:
            rows = sample(pred, w)
            ap = evaluate(pred)
            np.testing.assert_allclose(
                rows[0], [ap[lvl] for lvl in LEVELS], atol=1.0e-9, rtol=0
            )
        else:
            rows = external_sample(pred, gt, groups, w)
            np.testing.assert_allclose(rows[0, 0], diag["ap50"], atol=1.0e-9, rtol=0)
        if rows.shape != (4001, len(levels)) or not np.isfinite(rows).all():
            raise ValueError(k)
        values[k] = rows
        report["results"][k] = {
            "ap": dict(zip(levels, rows[0].tolist(), strict=True)),
            "display": diag,
        }
        print(s, k, np.round(rows[0] * 100, 4), flush=True)
    for k in (*ARMS, "pruned", "geometry", "temperature"):
        refs = sorted(set((*REFS, PARENTS.get(k, "yolo5m"))))
        if k == "yolo":
            refs.extend(["pruned", "geometry", "temperature"])
        elif k in ("geometry", "temperature"):
            refs.append("pruned")
        report["comparisons"][k] = {
            b: {
                lvl: delta(values[k][:, i], values[b][:, i])
                for i, lvl in enumerate(levels)
            }
            for b in refs
        }
    (OUT / f"{s}.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    return report


def decision(lock, panels):
    result = {}
    for k in ARMS:
        gates = {
            s: panels["wider"]["results"][k]["ap"][s] >= v
            for s, v in PLAN["public"]["targets"].items()
        }
        gates["budget"] = lock["cost"][k]["conv_mac"] <= PLAN["max_conv_mac"]
        for s in ["ufdd", "oi"]:
            for ref in ["yolo5m", "yolo11m"]:
                gates[s + "_vs_" + ref] = (
                    panels[s]["comparisons"][k][ref]["overall"]["lower16_pp"] > 0
                )
        result[k] = {"gates": gates, "passes": all(gates.values())}
    return result


if __name__ == "__main__":
    mode = sys.argv[1]
    if mode == "freeze":
        freeze()
    elif mode == "score":
        locked = verify()
        results = decision(locked, {s: score(s) for s in SPLITS})
        (OUT / "decision.json").write_text(json.dumps(results, indent=2) + "\n")
    elif mode == "inspect":
        for name in MODELS:
            if MODELS[name].exists():
                print(name, inspect(MODELS[name])["conv_mac"], flush=True)
        print(len(files()))
    else:
        raise ValueError(mode)
