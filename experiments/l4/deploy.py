"""One verified graph per image. No calibration data or diagnostics at deployment."""

import argparse
import json
import tempfile
from pathlib import Path

import numpy as np

from experiments.robust.data import digest

from .common import ZERO, finish
from .registry import ADAPTERS, FILES, LOCK, path


def resolve(key, arm):
    if key not in FILES or arm not in ("base", "zero", "few16", "shift"):
        raise ValueError(f"Unknown key or detector variant: {key}/{arm}")
    if not LOCK.is_file():
        raise ValueError("缺少 L4 實驗鎖定紀錄。")
    state = json.loads(LOCK.read_text())
    entry = state["models"][key]
    if arm == "shift":
        from .convert import compile_bytes

        options = json.loads((LOCK.parent / "confirm_lock.json").read_text())["models"]
        if key not in options:
            raise ValueError("l4-shift 僅適用於 " + ", ".join(options))
        model = path(key, "shift")
        if not model.exists():
            model.parent.mkdir(exist_ok=True, parents=True)
            if (
                not FILES[key].is_file()
                or digest(FILES[key]) != entry["before"]["sha256"]
            ):
                raise ValueError("原始權重與鎖定版本不同。")
            data, receipt = compile_bytes(FILES[key], "shift")
            if receipt["sha256"] != options[key]["sha256"]:
                raise ValueError("轉換結果與附加驗證不符。")
            with model.open("xb") as f:
                f.write(data)
        if digest(model) != options[key]["sha256"]:
            raise ValueError("只移中心版與鎖定版本不同。")
        return model
    expected = {
        "base": entry["before"]["sha256"],
        "zero": entry["after"]["sha256"],
        "few16": entry["few_sha"],
    }[arm]
    model = path(key, arm)
    if not model.is_file():
        if arm == "base" or not FILES[key].is_file():
            raise ValueError(
                f"缺少原版權重 {FILES[key].name}，請查看 experiments/l4/README.md。"
            )
        if digest(FILES[key]) != entry["before"]["sha256"]:
            raise ValueError("原始權重與鎖定版本不同。")
        theta = state["rules"]["zero"] if arm == "zero" else entry["few16"]
        model.parent.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(dir=model.parent) as tmp:
            candidate = Path(tmp) / "deployment.onnx"
            ADAPTERS[key].compile_model(key, np.asarray(theta, "d"), candidate)
            if digest(candidate) != expected:
                raise ValueError("重建的模型雜湊不符合紀錄。")
            model.hardlink_to(candidate)
    if digest(model) != expected:
        raise ValueError(f"L4 權重雜湊不符，拒絕使用 {model.name}。")
    return model


def detector(key, arm="zero", coreml=False):
    model = resolve(key, arm)
    module = ADAPTERS[key]
    infer = module.capture(key, coreml, path=model)

    def run(image):
        # ZERO asks the regular decoder to leave the graph outputs unchanged.
        # In particular it requests no additional DFL probe on fitted weights.
        return finish(module.replay(key, infer(image), ZERO))[:, :5]

    return run


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("keys", nargs="+", choices=sorted(FILES))
    parser.add_argument("--arm", choices=["base", "zero", "few16"], default="zero")
    args = parser.parse_args()
    for key in args.keys:
        print(key, resolve(key, args.arm))
