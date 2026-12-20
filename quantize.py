"""Post-training quantization. Use 64 development images, never the WIDER evaluation split."""

from zipfile import ZipFile

import onnx
import onnxruntime as ort
from onnxruntime.quantization import (
    CalibrationDataReader,
    QuantFormat,
    QuantType,
    quantize_static,
)

from dataset import SEED, decode
from engine import DATA, MODELS, cv2, letterbox, np
from wider import ground_truth


class Samples(CalibrationDataReader):
    def __init__(self):
        names = np.random.default_rng(SEED).permutation(list(ground_truth()))[:64]
        self.names = iter(names)
        self.zip = ZipFile(DATA / "val.zip")

    def get_next(self):
        name = next(self.names, None)
        if name is None:
            self.zip.close()
            return None
        im = decode(self.zip.read("WIDER_val/images/" + name))
        canvas = letterbox(im, 640)[0]
        return {"input.1": cv2.dnn.blobFromImage(canvas, 1 / 128, mean=(127.5,) * 3, swapRB=True)}


def quantize():
    ort.set_default_logger_severity(3)
    model = onnx.version_converter.convert_version(onnx.load(MODELS / "det_500m.onnx"), 13)
    for out in model.graph.output:
        out.type.tensor_type.shape.dim[0].ClearField("dim_value")
        out.type.tensor_type.shape.dim[0].dim_param = "anchors_" + out.name
    onnx.checker.check_model(model)
    # Retain float regression outputs and sigmoid. Use channel-specific scales for convolution.
    quantize_static(
        model,
        MODELS / "det_int8.onnx",
        Samples(),
        quant_format=QuantFormat.QDQ,
        activation_type=QuantType.QUInt8,
        weight_type=QuantType.QInt8,
        per_channel=True,
        op_types_to_quantize=["Conv"],
    )
    onnx.checker.check_model(onnx.load(MODELS / "det_int8.onnx"))


if __name__ == "__main__":
    quantize()
