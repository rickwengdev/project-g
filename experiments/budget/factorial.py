"""Direct ONNX controls for the two effects in arm A, never additional candidates."""

import numpy as np
import onnx
from onnx.numpy_helper import to_array
from .run import MODELS


def build():
    base = onnx.load(MODELS["pruned"])
    combined = onnx.load(MODELS["yolo"])
    assert base.graph.node == combined.graph.node
    for name in ("geometry", "temperature"):
        m = onnx.ModelProto()
        m.CopyFrom(base)
        changed = 0
        for old, new in zip(
            m.graph.initializer, combined.graph.initializer, strict=True
        ):
            assert old.name == new.name
            if old == new:
                continue
            assert old.name.startswith("model.23.m.")
            a, b = to_array(old).copy(), to_array(new)
            np.testing.assert_allclose(b[4::6], a[4::6] * 0.7, atol=1.0e-6, rtol=1.0e-6)
            np.testing.assert_array_equal(b[5::6], a[5::6])
            use = (
                np.arange(18) % 6 == 4
                if name == "temperature"
                else np.arange(18) % 6 < 4
            )
            a[use] = b[use]
            old.CopyFrom(onnx.numpy_helper.from_array(a, old.name))
            changed += 1
        assert changed == 6
        onnx.checker.check_model(m, full_check=True)
        onnx.save(m, MODELS[name])


if __name__ == "__main__":
    build()
