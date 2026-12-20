"""Check ONNX operator budgets and trace every initializer to PyTorch state."""

from __future__ import annotations

import math
from collections import Counter
from pathlib import Path

import numpy as np
import onnx

if __package__:
    from . import yv2_schema as schema
else:
    import yv2_schema as schema


def profile(path):
    """Batch-one Conv and rank-two MatMul MACs inferred from an exported graph."""
    p = Path(path)
    plan, _ = schema.extract(p, clean=True)
    m = onnx.load_model_from_string(p.read_bytes())
    onnx.checker.check_model(m)
    g = onnx.shape_inference.infer_shapes(m, strict_mode=True, data_prop=True).graph
    dims = {
        v.name: tuple(d.dim_value for d in v.type.tensor_type.shape.dim)
        for v in (*g.input, *g.value_info, *g.output)
    }
    dims.update({v.name: tuple(v.dims) for v in g.initializer})
    cost = Counter()
    kinds = Counter(n.op_type for n in g.node)
    for n in g.node:
        if n.op_type not in ("Conv", "MatMul"):
            continue
        x, w, y = dims[n.input[0]], dims[n.input[1]], dims[n.output[0]]
        if not x or not y or min(*x, *y, *w) < 1 or x[0] != 1 or y[0] != 1:
            raise ValueError("Incomplete inference shape " + n.name)
        if n.op_type == "Conv":
            groups = next(a.i for a in n.attribute if a.name == "group")
            if x[1] != w[1] * groups or y[1] != w[0]:
                raise ValueError("Unexpected grouped convolution")
            cost["Conv"] += math.prod(w) * math.prod(y[2:])
        else:
            if len(x) != 2 or w != (x[-1], y[-1]):
                raise ValueError("Unsupported MatMul")
            cost["MatMul"] += math.prod(y) * x[-1]
    if cost != {"Conv": 10368259840, "MatMul": 10752}:
        raise ValueError("Unexpected computation")
    return {
        "schema_sha256": schema.sha256(plan),
        "initializers": len(g.initializer),
        "nodes": len(g.node),
        "node_types": dict(kinds),
        "conv_mac": cost["Conv"],
        "matmul_mac": cost["MatMul"],
        "total_mac": sum(cost.values()),
        "inputs": {v.name: dims[v.name] for v in g.input},
        "outputs": {v.name: dims[v.name] for v in g.output},
    }


def dependencies(net, initial, trained, source=None):
    """Map all 285 physical learned tensors, including the 25 logical aliases."""
    slots, aliases, uses, constants = schema.describe(net._plan)
    clean_plan, original = schema.extract(initial)
    tuned_plan, current = schema.extract(trained)
    if clean_plan != tuned_plan or clean_plan != net._plan or not net.clean:
        raise ValueError("Incompatible graph family")
    published = None if source is None else schema.extract(source)[1]
    rows = {}
    portable = set()
    folded = {}
    for base in net._pair_names:
        weight = base + ".conv.weight"
        bias = base + ".conv.bias"
        keys = [base + ".bn." + suffix for suffix in ("weight", "running_var")]
        folded[weight] = ("fold_weight", [weight, *keys])
        folded[bias] = (
            "fold_bias",
            [base + ".bn.bias", base + ".bn.running_mean", *keys],
        )
    equal = []
    unchanged = []
    for name, shape in slots.items():
        if name in folded:
            kind, keys = folded[name]
        elif name in schema.LINEARS:
            kind, keys = "transpose", [schema.LINEARS[name]]
        else:
            kind, keys = "direct", [name]
        portable.update(keys)
        entry = {
            "shape": shape,
            "operation": kind,
            "clean_sources": keys,
            "logical_uses": uses[name],
        }
        if published is not None:
            same = np.array_equal(original[name], published[name])
            entry["clean_equals_release"] = same
            if same:
                equal.append(name)
        if np.array_equal(original[name], current[name]):
            unchanged.append(name)
        rows[name] = entry
    trainable = dict(net.named_parameters())
    buffers = dict(net.named_buffers())
    bn_tracking = {k for k in buffers if k.endswith(".num_batches_tracked")}
    if portable != set(trainable) | (set(buffers) - bn_tracking):
        raise ValueError("Incomplete PyTorch dependency accounting")
    if len(bn_tracking) != 95 or len(portable) != 489:
        raise ValueError("Unexpected clean model state")
    return {
        "schema_sha256": schema.sha256(clean_plan),
        "coverage": {
            "nominal_initializers": 288,
            "fixed_anchors": len(schema.ANCHOR_NAMES),
            "physical_learned_slots": len(slots),
            "logical_uses": sum(map(len, uses.values())),
            "identity_aliases": len(aliases),
            "clean_unique_parameter_tensors": len(trainable),
            "clean_unique_trainable_scalars": sum(
                p.numel() for p in trainable.values()
            ),
            "clean_running_mean_variance_tensors": len(buffers) - len(bn_tracking),
            "training_only_bn_counters": len(bn_tracking),
            "mapped_clean_state_tensors": len(portable),
            "unaccounted_trainable_or_stat_tensors": 0,
            "stripped_float_bytes": sum(
                4 * math.prod(shape) for shape in slots.values()
            ),
            "operations": dict(Counter(row["operation"] for row in rows.values())),
            "fixed_nodes": constants,
        },
        "release_equal_at_scratch_init": None if published is None else equal,
        "unchanged_after_synthetic_updates": unchanged,
        "anchor_names": schema.ANCHOR_NAMES,
        "anchors": schema.ANCHORS,
        "aliases": aliases,
        "slots": rows,
    }
