"""Keep only the age branch and expose its pooled features for re-training."""

import onnx
from onnx import TensorProto, helper

from engine import MODELS


def export():
    model = onnx.load(MODELS / "genderage.onnx")
    graph = model.graph
    outputs = ["flatten_258", "fullyconnected1"]
    needed = set(outputs)
    nodes = []
    for node in reversed(graph.node):
        if needed.intersection(node.output):
            nodes.append(node)
            needed.update(node.input)
    weights = [w for w in graph.initializer if w.name in needed]
    result = [
        helper.make_tensor_value_info(k, TensorProto.FLOAT, [1, n]) for k, n in zip(outputs, [256, 1])
    ]
    model.graph.CopyFrom(
        helper.make_graph(nodes[::-1], "age_features", [graph.input[0]], result, weights)
    )
    onnx.checker.check_model(model)
    onnx.save(model, MODELS / "age_features.onnx")


if __name__ == "__main__":
    export()
