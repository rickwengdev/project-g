"""Run the original decoder on a single verified ONNX file."""

import json
from pathlib import Path
from tempfile import TemporaryDirectory

from experiments.l4.common import ZERO, finish
from experiments.robust.data import digest

from .core import DIRECT, FILES, LOCK, capture, replay, target
from .standalone import compile_bytes


def resolve(key, method):
    if method not in ("base", *DIRECT) or key not in FILES:
        raise ValueError("未知的權重或修正方法。")
    record = json.loads(LOCK.read_text())["models"][key]
    expected = (
        record["before"]["sha256"]
        if method == "base"
        else record[method]["cost"]["sha256"]
    )
    file = target(key, method)
    if not file.exists() and method != "base" and FILES[key].is_file():
        if digest(FILES[key]) != record["before"]["sha256"]:
            raise ValueError("原模型與鎖定版本不符。")
        data, receipt = compile_bytes(FILES[key], method)
        if receipt["output_sha256"] != expected:
            raise ValueError("權重轉換結果與鎖定版本不符。")
        file.parent.mkdir(parents=True, exist_ok=True)
        with TemporaryDirectory(dir=file.parent) as d:
            tmp = Path(d) / "model.onnx"
            tmp.write_bytes(data)
            file.hardlink_to(tmp)
    if not file.is_file() or digest(file) != expected:
        raise ValueError(
            f"未找到已核對的模型 {file.name}，請查看 experiments/adapt/README.md。"
        )
    return file


def detector(key, method="pure", coreml=False):
    graph = resolve(key, method)
    net = capture(key, coreml, graph)

    def run(img_bgr):
        rows = net(img_bgr)
        return finish(replay(key, rows, ZERO))[:, :5]

    return run
