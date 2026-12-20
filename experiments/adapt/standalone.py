"""CLI entry point used by the portable build. No inference, gradients or calibration images."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import onnx

if __package__:
    from experiments.l4.convert import load, signature, transform

    from .core import OUT as DATA
    from .prior import fully_unlabeled
    from .project import make_ops
    from .rules import adapt
else:
    from converter_support.prior import fully_unlabeled
    from converter_support.project import make_ops
    from converter_support.readout import load, signature, transform
    from converter_support.rules import adapt

    DATA = Path(__file__).resolve().parent


def compile_bytes(src, mode="pure"):
    if mode not in ("pure", "adapt"):
        raise ValueError("Unknown mode")
    model = load(Path(src))
    signature_id = signature(model)
    index = json.loads((DATA / "layouts.json").read_text())
    if signature_id not in index["graphs"]:
        raise ValueError("不相容的 ONNX 結構，無法可靠決定錨框和輸出定義。")
    entry = index["graphs"][signature_id]
    key = entry["layout"]
    original = hashlib.sha256(Path(src).read_bytes()).hexdigest()
    if original in index["already_transformed"] or any(
        v.key == "project_g_l4" for v in model.metadata_props
    ):
        raise ValueError("已處理過的模型，拒絕再次轉換。")
    if mode == "pure":
        t = fully_unlabeled(key, model)
        n = 0
    else:
        bank = json.loads((DATA / "bank.json").read_text())
        labels = index["family"]
        names = sorted(k for k in bank if labels[k] != entry["family"])
        reference = {
            "features": [bank[k]["x"] for k in names],
            "intervals": [bank[k]["interval"] for k in names],
            "theta": [bank[k]["theta"] for k in names],
            "group": [labels[k] for k in names],
        }
        n = len(names)
        t = adapt(key, model, reference)
    if (
        t.shape != (3, 5)
        or not np.isfinite(t).all()
        or np.any(np.abs(t) > [0.035, 0.035, 0.080001, 0.080001, 0.100001])
        or np.any(t[:, 4] > 0)
    ):
        raise ValueError("Unexpected transform")
    ops = make_ops(model, key, t)
    updates = transform(model, ops)
    if signature(model) != signature_id:
        raise ValueError("Graph changed during conversion")
    known = original == entry["base"]
    if not known:
        prop = model.metadata_props.add()
        prop.key = "project_g_l4"
        prop.value = "weights-v1:" + mode
    onnx.checker.check_model(model)
    result = model.SerializeToString()
    sha = hashlib.sha256(result).hexdigest()
    if known and sha != entry[mode]:
        raise ValueError("權重雜湊未通過，請確認使用釘選版本與相同的浮點運算環境。")
    return result, {
        "layout": entry["key"],
        "measured": known,
        "method": mode,
        "input_sha256": original,
        "output_sha256": sha,
        "coefficients": t.tolist(),
        "source_experts": n,
        "tensor_changes": updates,
        "added_nodes": 0,
    }


def main():
    parser = argparse.ArgumentParser(
        description="不讀影像的偵測頭權重自適應，適用於相容的人臉模型。"
    )
    parser.add_argument("source", type=Path)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--mode", choices=["pure", "adapt"], default="pure")
    args = parser.parse_args()
    blob, receipt = compile_bytes(args.source, args.mode)
    with args.out.open("xb") as f:
        f.write(blob)
    print(json.dumps(receipt, indent=2))


if __name__ == "__main__":
    main()
