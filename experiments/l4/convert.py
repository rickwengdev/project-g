"""Offline compiler for the locked operator on matching, independently trained ONNX graphs.

Only raw parameters are transformed. There is no image path, optimizer, runtime
session, or target-specific coefficient file on this path.
"""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import onnx
from onnx import numpy_helper as nh

HERE = Path(__file__).resolve().parent
CATALOG = HERE / "layouts.json"
if not CATALOG.is_file():
    CATALOG = HERE.parents[1] / "reports/l4/layouts.json"


def load(p):
    m = onnx.load(p, load_external_data=False)
    if any(
        v.external_data or v.data_location == onnx.TensorProto.EXTERNAL
        for v in m.graph.initializer
    ):
        raise ValueError("External parameters are not supported")
    if m.functions or m.graph.sparse_initializer or any(n.domain for n in m.graph.node):
        raise ValueError("Unsupported custom or sparse graph")
    onnx.checker.check_model(m)
    return m


def signature(m):
    """Conservative contract. Preserve constant selectors, gains, anchors and reshape data."""
    h = hashlib.sha256()
    g = m.graph
    params = {
        k
        for node in g.node
        if node.op_type == "Conv"
        for k in node.input[1:]
        if "face_select" not in k
    }

    def add(x):
        h.update(len(x).to_bytes(8, "little"))
        h.update(x)

    for seq in (m.opset_import, g.input, g.output, g.node):
        for v in seq:
            add(v.SerializeToString())
    for v in sorted(g.initializer, key=lambda t: t.name):
        if v.name in params:
            if (
                v.data_type != onnx.TensorProto.FLOAT
                or not np.isfinite(nh.to_array(v)).all()
            ):
                raise ValueError("Expected finite fp32 convolution tensors")
            add(json.dumps([v.name, v.data_type, list(v.dims)]).encode())
        else:
            add(v.SerializeToString())
    return h.hexdigest()


def transform(m, ops):
    tensors = {v.name: v for v in m.graph.initializer}
    changed = []
    for name, sections in ops.items():
        old = nh.to_array(tensors[name])
        new = old.astype("d")
        for section in sections:
            start = section["start"]
            b = np.asarray(section["add"], "d")
            mat = np.asarray(section["matrix"], "d")
            x = new[start : start + len(b)].reshape(len(b), -1)
            if mat.size:
                x[:] = mat @ x
            x += b[:, None]
        result = new.astype(old.dtype)
        if not np.isfinite(result).all():
            raise ValueError("Nonfinite corrected tensor")
        if not np.array_equal(old, result):
            tensors[name].CopyFrom(nh.from_array(result, name))
            changed.append(name)
    return sorted(changed)


def compile_bytes(input_path, mode="zero"):
    if mode not in ("zero", "shift"):
        raise ValueError(mode)
    input_path = Path(input_path)
    m = load(input_path)
    fingerprint = signature(m)
    catalog = json.loads(CATALOG.read_text())
    if catalog["version"] != 1 or fingerprint not in catalog["graphs"]:
        raise ValueError(
            "不支援這個 ONNX 計算圖。請核對模型結構、輸出座標定義和匯出版本。"
        )
    entry = catalog["graphs"][fingerprint]
    original = hashlib.sha256(input_path.read_bytes()).hexdigest()
    if original in (entry["zero"], entry["few16"], entry.get("shift")) or any(
        p.key == "project_g_l4" for p in m.metadata_props
    ):
        raise ValueError("這個版本已套用修正，拒絕重複處理。")
    if mode not in entry:
        raise ValueError("只移中心版限於完成附加驗證的七個匯出結構。")
    updates = transform(m, entry["ops" if mode == "zero" else "shift_ops"])
    if not updates or signature(m) != fingerprint:
        raise ValueError("Unexpected change to graph contract")
    if original != entry["base"]:
        tag = m.metadata_props.add()
        tag.key = "project_g_l4"
        tag.value = "v1:" + mode
    onnx.checker.check_model(m)
    data = m.SerializeToString()
    result = hashlib.sha256(data).hexdigest()
    if original == entry["base"] and result != entry[mode]:
        raise ValueError("重建結果與鎖定版本不同。")
    return data, {
        "layout": entry["key"],
        "mode": mode,
        "input": original,
        "sha256": result,
        "measured_checkpoint": original == entry["base"],
        "changed": updates,
    }


def main():
    cli = argparse.ArgumentParser(
        description="套用零校準係數，不讀取影像。只接受與已驗證匯出結構及人臉輸出定義相同的 FP32 模型。"
    )
    cli.add_argument("source", type=Path)
    cli.add_argument("--out", type=Path, required=True)
    cli.add_argument("--mode", choices=("zero", "shift"), default="zero")
    args = cli.parse_args()
    data, report = compile_bytes(args.source, args.mode)
    with args.out.open("xb") as f:
        f.write(data)
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
