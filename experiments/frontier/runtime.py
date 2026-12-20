"""Unified batch-one ONNX runners. Explicit CPU or Core ML with CPU fallback."""

import onnx
import onnxruntime as rt

from .assets import LOCAL, path


def model_file(name):
    return {
        "yunet": LOCAL.parents[1] / "models/yunet.onnx",
        "yolo": LOCAL.parents[1] / "models/yoloface_8n.onnx",
        "mbf": LOCAL.parents[1] / "models/w600k_mbf.onnx",
        "scrfd05": LOCAL.parents[1] / "models/det_500m.onnx",
    }.get(name, path(name))


class Session:
    def __init__(self, name, size, coreml=False, *, file=None):
        cfg = rt.SessionOptions()
        cfg.log_severity_level = 3
        cfg.inter_op_num_threads = cfg.intra_op_num_threads = 1
        file = model_file(name) if file is None else file
        providers = ["CPUExecutionProvider"]
        model = str(file)
        if coreml:
            m = onnx.load(file)
            shape = m.graph.input[0].type.tensor_type.shape.dim
            for i, n in [(0, 1), (2, size), (3, size)]:
                shape[i].dim_value = n
            if size != 640 and name.startswith("scrfd"):
                for i, out in enumerate(m.graph.output):
                    out.type.tensor_type.shape.dim[0].dim_value = 2 * (size // (8 << (i % 3))) ** 2
            model = m.SerializeToString()
            providers.insert(
                0, ("CoreMLExecutionProvider", {"ModelFormat": "MLProgram", "MLComputeUnits": "ALL"})
            )
        self.net = rt.InferenceSession(model, cfg, providers=providers)
        self.key = self.net.get_inputs()[0].name
        if coreml and "CoreMLExecutionProvider" not in self.net.get_providers():
            raise RuntimeError("Core ML unavailable")

    def run(self, x):
        return self.net.run(None, {self.key: x})
