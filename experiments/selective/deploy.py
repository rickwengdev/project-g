"""Opt-in, single-pass detectors. Calibration is strictly offline.

A pre-existing graph is verified against a pinned calibration lock before it
can be used. When absent, rebuild only from the exact original and the signed
decision content. Runtime does not load a committee or calibration corpus.
"""

import json
from tempfile import TemporaryDirectory

import numpy as np

from experiments.l4.common import ZERO, finish

from . import models, target
from .common import OUT, ROOT, digest

PRIMARY = "c71b739753eadc1697ec61a076efd65d3dd5c0244669e792eba1c15c5d78d624"
EXTRAS = {
    "yv2": "351c22585d0dc70ea5507f708bb08085c2d04363c6ef1f78266e85e2965b13f2",
    "slim1": "abdebfc6c831e71a5a61a250d7341e9509948eddf1f4002d9c88e8c79a3d8bda",
}
ARMS = ("base", "cert", "field", "real")


def locked(path, sha):
    if not path.is_file() or sha != digest(path):
        raise ValueError(f"校驗失敗，請核對 {path.name} 的實驗版本。")
    return json.loads(path.read_text())


def decision(k, arm):
    if arm not in ARMS:
        raise ValueError(
            "適用的版本為 selective-base、selective-cert、selective-field 或 selective-real。"
        )
    if k in models.FILES:
        e = locked(OUT / "freeze.json", PRIMARY)["models"][k]
        src = models.FILES[k]
        dest = ROOT / "weights" / f"{k}_{arm}.onnx"
        if arm != "base":
            rec = locked(OUT / "decisions" / f"{k}_{arm}.json", e["proofs"][arm])
            t = np.asarray(e["theta"][arm], "d")
            refuse = e[arm]["abstain"]
    elif k in EXTRAS:
        e = locked(target.REPORT / k / "lock.json", EXTRAS[k])
        src = target.src(k)
        dest = target.WORK / k / f"{arm}.onnx"
        if arm != "base":
            rec = locked(target.REPORT / k / (arm + ".json"), e[arm]["receipt"])
            t = np.asarray(e[arm]["theta"], "d")
            refuse = e[arm]["refused"]
    else:
        raise ValueError("這份權重不在已驗證的清單內。")
    if not src.is_file() or digest(src) != e["before"]["sha256"]:
        raise ValueError(f"需要與實驗相同的原始模型 {src.name}。")
    if arm == "base":
        return src, src, ZERO.copy(), e["before"]["sha256"]
    sha = e[arm]["cost"]["sha256"]
    if (
        not np.array_equal(t, rec["theta"])
        or t.shape != (3, 5)
        or not np.isfinite(t).all()
        or bool(t.any()) == refuse
        or (sha == e["before"]["sha256"]) != refuse
    ):
        raise ValueError("校正係數與拒絕紀錄不一致。")
    return src, src if refuse else dest, t, sha


def resolve(k, arm):
    src, dest, t, sha = decision(k, arm)
    if dest == src:
        return src
    if not dest.exists():
        dest.parent.mkdir(parents=True, exist_ok=True)
        with TemporaryDirectory(dir=dest.parent) as temp:
            from pathlib import Path

            file = Path(temp) / "candidate.onnx"
            compiler = models.compiled if k in models.FILES else target.compile_graph
            out = compiler(k, t, file)
            if out != file or digest(file) != sha:
                raise ValueError("重建輸出與原測試不一致。")
            try:
                dest.hardlink_to(file)
            except FileExistsError:
                pass  # Another startup may have completed concurrently. Verify below.
    if not dest.is_file() or digest(dest) != sha:
        raise ValueError("本機模型內容與鎖定版本不符，已停止推論。")
    return dest


def detector(k, arm="cert", coreml=False):
    path = resolve(k, arm)
    impl = models if k in models.FILES else target
    net = impl.capture(k, path, coreml=coreml)

    def predict(im):
        return finish(impl.replay(k, net(im), ZERO))[:, :5]

    return predict
