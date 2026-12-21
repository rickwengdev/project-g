"""Opt-in detector modes using the pinned ONNX or a post-decoder transformation."""

import json
from functools import lru_cache
from zipfile import ZipFile

from experiments.l4.common import finish
from experiments.selective import models
from experiments.selective.delta.geometry import apply

from ..common import BASE, DATA, digest
from . import patch

RULES = "3a716ce630fe3e4a6e5c4a871c58235d5a2af5487e311a7bd75b5fbcd18eb218"
MODES = ("base", "plain", "minimax", "folded")


@lru_cache(maxsize=1)
def catalog():
    path = BASE / "output/universal_delta/project-g-delta.zip"
    with ZipFile(path) as z:
        raw = z.read("rules.json")
    if patch.sha(raw) != RULES:
        raise ValueError("算子設定的 SHA-256 不符合驗收版本。")
    return json.loads(raw)["models"]


def resolve(k, mode="base"):
    if mode not in MODES or k not in catalog() or k not in models.FILES:
        raise ValueError("這個模型未列入 26 份通用 δ 驗證清單。")
    spec = catalog()[k]
    src = models.FILES[k]
    if not src.is_file() or digest(src) != spec["source"]:
        raise ValueError(f"原始模型缺失或檔案不符 {src.name}")
    if mode != "folded" or spec["output"] == spec["source"]:
        return src
    dest = DATA / "face/onnx" / (k + ".onnx")
    if not dest.exists():
        try:
            patch.write(patch.update(src.read_bytes(), spec), dest)
        except FileExistsError:
            pass
    if not dest.is_file() or digest(dest) != spec["output"]:
        raise ValueError("折疊後權重與經過測試的版本不同。")
    return dest


def detector(k, mode, coreml=False):
    net = models.capture(k, resolve(k, mode), coreml=coreml)
    delta = None
    if mode in ("plain", "minimax"):
        name = "constant4" if mode == "plain" else "worst4"
        delta = catalog()[k]["post"][name][0]

    def run(bgr):
        p = finish(models.replay(k, net(bgr)))[:, :5]
        return p if delta is None else apply(p, delta)

    return run
