"""Opt-in detector modes using the pinned ONNX or a post-decoder transformation."""

import json
from functools import lru_cache
from zipfile import ZipFile

from experiments.l4.common import finish
from experiments.selective import models
from experiments.selective.delta.geometry import apply
from experiments.selective.heavy import models as larger

from ..common import BASE, DATA, digest
from . import patch

RULES = "2b203ddb3543b0af529295f26f8fe28a72ec96bf88724e09e77dd0f7d3b1c5fe"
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
    adapter = larger if k in larger.KEYS else models
    if mode not in MODES or k not in catalog() or k not in adapter.FILES:
        raise ValueError("這個模型未列入 28 份通用 δ 驗證清單。")
    spec = catalog()[k]
    src = adapter.FILES[k]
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
    adapter = larger if k in larger.KEYS else models
    net = adapter.capture(k, resolve(k, mode), coreml=coreml)
    delta = None
    if mode in ("plain", "minimax"):
        name = "constant4" if mode == "plain" else "worst4"
        delta = catalog()[k]["post"][name][0]

    def run(bgr):
        p = finish(adapter.replay(k, net(bgr)))[:, :5]
        return p if delta is None else apply(p, delta)

    return run
