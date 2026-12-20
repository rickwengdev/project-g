"""Offline graph, subspace and adapter invariants for the frozen development run."""

import json
from hashlib import sha256

import numpy as np
import onnx
from onnx import numpy_helper

from experiments.single.audit import verify_graph
from experiments.single.head import layout, load_graph

from .cache import DATA, KEY, OUT, load
from .export import chosen, compose
from .rank import modes
from .trace import spatial


def run():
    for domain, part in (("wider", "val"), ("ufdd", "test"), ("external", "dev")):
        try:
            next(load(domain, part))
        except ValueError as e:
            assert "Development splits only" in str(e)
        else:
            raise AssertionError("Invalid partition accepted")
    m = modes()
    np.testing.assert_allclose(m @ m.T, np.eye(len(m)), atol=1.0e-12)
    block = np.arange(80 * 80, dtype="f").reshape(1, 80, 80)
    np.testing.assert_equal(spatial(block, np.array([0]))[0, 0], [[0, 0, 0], [0, 0, 1], [0, 80, 81]])
    lock = json.loads((OUT / "lock.json").read_text())
    data = (DATA / "candidate.onnx").read_bytes()
    assert sha256(data).hexdigest() == lock["sha256"]
    stock = load_graph(KEY)
    frozen = onnx.load_from_string(data)
    assert verify_graph(stock, frozen) == lock["changed_only"]
    assert len(frozen.graph.output) == 9 and lock["budget"]["conv_mac"] == 13340684800
    geom, rank = chosen(lock["winner"])
    assert compose(geom, rank).SerializeToString() == data
    heads, _ = layout(stock)
    before, after = [
        {t.name: numpy_helper.to_array(t) for t in g.graph.initializer} for g in (stock, frozen)
    ]
    for k in heads[0][0]:
        np.testing.assert_array_equal(before[k][1:], after[k][1:])
    for k in heads[0][1]:
        np.testing.assert_array_equal(before[k][4:], after[k][4:])
        delta = after[k][:4].astype("d") - before[k][:4]
        np.testing.assert_allclose(delta[:2] + delta[2:], 0, atol=1.0e-6)
    print("OK", lock["sha256"])


if __name__ == "__main__":
    run()
