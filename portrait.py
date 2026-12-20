"""Shared features for close-up portraits. No second image network for age."""

from engine import MODELS, Detector, Net, aligned, cv2, np, unit
from model import Heads

TAPS = {"405": 256, "448": 256, "477": 512, "509": 512}
WEIGHTS = "portrait_encoder.onnx"


def export_encoder():
    import onnx
    from onnx import TensorProto, helper

    model = onnx.load(MODELS / "w600k_mbf.onnx")
    graph = model.graph
    pooled = []
    for key in TAPS:
        output = f"pool_{key}"
        graph.node.append(helper.make_node("GlobalAveragePool", [key], [output]))
        pooled.append(output)
    graph.node.append(helper.make_node("Concat", pooled, ["stats4d"], axis=1))
    graph.node.append(helper.make_node("Flatten", ["stats4d"], ["stats"]))
    graph.output.append(
        helper.make_tensor_value_info("stats", TensorProto.FLOAT, [1, sum(TAPS.values())])
    )
    onnx.checker.check_model(model)
    onnx.save(model, MODELS / WEIGHTS)


def portrait_features(v, z):
    return np.concatenate((unit(v), z), axis=-1)


def portrait_detector():
    return Detector("int8", 160, 0.45)


class PortraitHeads(Heads):
    def __init__(self):
        super().__init__(MODELS / "project_g_portrait.npz")

    def estimate(self, v, z):
        features = portrait_features(v, z)
        return np.clip(features @ self.params["age_weights"] + self.params["age_bias"], 0, 110)


class PortraitEncoder:
    def __init__(self):
        self.net = Net(WEIGHTS)

    def encode(self, crop):
        blob = cv2.dnn.blobFromImage(crop, 1 / 127.5, mean=(127.5,) * 3, swapRB=True)
        v, z = self.net.run(blob)
        return v[0], z[0]

    def __call__(self, image, face):
        return self.encode(aligned(image, face))


if __name__ == "__main__":
    export_encoder()
