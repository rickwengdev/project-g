"""A single-input, model-only CLI. Bundled under facecert/ by build.py."""

import argparse
import json
import os
import sys
from pathlib import Path

import onnx
from google.protobuf.message import DecodeError

from . import cert, cert_compact, cert_yv2, project, readout, six, yv2
from .catalog import LAYOUTS
from .schema import MAX_MODEL_BYTES, digest, parse, signature
from .stamp import CODE_SHA256

FORMAT = "project-g/weight-certificate/1"
SUFFIX = ".face-cert.json"
MAX_RECEIPT_BYTES = 8 * 1024**2

ALIASES = {
    "clean": "yv2",
    "yolo-facev2": "yv2",
    "yolov11": "yolo11",
    "yolov12": "yolo12",
    **{f"yolo{i}": f"yolov{i}" for i in (5, 6, 7, 8)},
}


def canonical(v):
    return json.dumps(
        v, sort_keys=True, allow_nan=False, separators=(",", ":")
    ).encode()


def _pairs(pairs):
    obj = {}
    for k, v in pairs:
        if k in obj:
            raise ValueError("JSON 含重複欄位。")
        obj[k] = v
    return obj


def _nonfinite(value):
    raise ValueError(f"不允許非有限 JSON 數值 {value}")


def _load(path, limit):
    if path.is_symlink() or not path.is_file() or path.stat().st_size > limit:
        raise ValueError(f"請使用未超過上限的本機一般檔案 {path}")
    with path.open("rb") as f:
        data = f.read(limit + 1)
    if not data or len(data) > limit:
        raise ValueError("檔案為空或過大。")
    return data


def _receipt(path):
    obj = json.loads(
        _load(path, MAX_RECEIPT_BYTES).decode("utf-8"),
        object_pairs_hook=_pairs,
        parse_constant=_nonfinite,
    )
    if not isinstance(obj, dict) or obj.get("format") != FORMAT:
        raise ValueError("不支援的證書格式。")
    canonical(obj)
    return obj


def sidecar(path):
    return path.with_name(path.name + SUFFIX)


def _raw(path):
    src = _load(path, MAX_MODEL_BYTES)
    marker = sidecar(path)
    if marker.is_symlink() or marker.exists():
        old = _receipt(marker)
        if old.get("output_sha256") == digest(src):
            raise ValueError("此 ONNX 與相鄰證書的已輸出版本相符，拒絕重複處理。")
        raise ValueError("相鄰證書與輸入不符，請確認檔案來源及原始版本。")
    return src


def _match(m, arch):
    sig = signature(m)
    if sig not in LAYOUTS:
        raise ValueError("ONNX 拓撲、輸出、張量維度或解碼常數不相容。")
    key, family, layout = LAYOUTS[sig]
    tag = ALIASES.get(arch.lower(), arch.lower())
    if tag not in (key, family):
        raise ValueError(f"指定架構 {arch} 與檢測到的 {family}/{key} 不符。")
    return key, family, layout, sig


def _fold(m, key, layout, t):
    if key == "yv2":
        yv2.rewrite(m, t)
    elif key == "slim1":
        readout.slim(m, t)
    elif key in ("m6n", "m6s"):
        six.rewrite(m, t)
    elif key in ("ys05", "ys25", "ys10"):
        six.scrfd(m, t)
    else:
        readout.transform(m, project.make_ops(m, layout, t))


def _parameters(m):
    return {
        t.name: digest(t.SerializeToString(deterministic=True))
        for t in m.graph.initializer
    }


def evaluate(raw, arch, claim=None):
    """Issue, or independently reconstruct and compare, a complete receipt."""
    m = parse(raw)
    key, family, layout, sig = _match(m, arch)
    if claim is not None and claim.get("input_sha256") != digest(raw):
        raise ValueError("證書綁定的原始檔案不同。")
    adapter = {"yv2": cert_yv2, "slim1": cert_compact}.get(key, cert)
    t, proof = adapter.propose(key, m)
    if claim is not None:
        verify_proof = claim.get("certificate")
        if not isinstance(verify_proof, dict) or canonical(verify_proof) != canonical(
            proof
        ):
            raise ValueError("證書與重新計算的證據有差異。")
    else:
        verify_proof = proof
    if not adapter.verify(key, m, t, verify_proof):
        raise ValueError("角點下界、更新步長或證書驗證失敗。")
    if bool(t.any()) == bool(proof["abstain"]):
        raise ValueError("拒絕狀態與參數不符。")
    changed = []
    if proof["abstain"]:
        blob = raw
    else:
        before = _parameters(m)
        _fold(m, key, layout, t)
        onnx.checker.check_model(m)
        if signature(m) != sig:
            raise ValueError("投影改變圖形、解碼或張量維度。")
        after = _parameters(m)
        changed = sorted(k for k in after if before[k] != after[k])
        if not changed:
            raise ValueError("投影沒有可表示的張量變化。")
        blob = m.SerializeToString()
    receipt = {
        "format": FORMAT,
        "code_sha256": CODE_SHA256,
        "key": key,
        "family": family,
        "layout_sha256": sig,
        "input_sha256": digest(raw),
        "output_sha256": digest(blob),
        "input_bytes": len(raw),
        "output_bytes": len(blob),
        "previous_version": {
            "model_version": int(m.model_version),
            "ir_version": int(m.ir_version),
            "producer": m.producer_name,
            "producer_version": m.producer_version,
        },
        "node_count": len(m.graph.node),
        "changed_tensors": changed,
        "certificate": proof,
    }
    if claim is not None and canonical(claim) != canonical(receipt):
        raise ValueError("存證欄位或輸出雜湊不符。")
    return blob, receipt


def _write_new(items):
    """Exclusive creation. On a write error remove only this run's new files."""
    created = []
    try:
        for dest, payload in items:
            with dest.open("xb") as f:
                created.append(dest)
                f.write(payload)
                f.flush()
                os.fsync(f.fileno())
    except BaseException:
        for dest in reversed(created):
            dest.unlink(missing_ok=True)
        raise


def _pretty(receipt):
    data = (json.dumps(receipt, indent=2, allow_nan=False) + "\n").encode()
    if len(data) > MAX_RECEIPT_BYTES:
        raise ValueError("產生的證書超出大小限制。")
    return data


def _run(args):
    raw = _raw(args.source)
    requested = args.command
    artifact = getattr(args, "out", None)
    receipt = getattr(args, "receipt", None)
    reserved = sidecar(args.source).resolve()
    if (requested == "issue" and receipt.resolve() == reserved) or (
        requested in ("run", "apply") and artifact.resolve() == reserved
    ):
        raise ValueError("此名稱保留給原始 ONNX 的相鄰證書，請另選新檔名。")
    if requested in ("verify", "apply"):
        if receipt is None:
            if artifact is None:
                raise ValueError("verify 需要指定 --receipt 或 --out。")
            receipt = sidecar(artifact)
        supplied = _receipt(receipt)
    else:
        supplied = None
    blob, row = evaluate(raw, args.arch, supplied)
    if requested == "verify":
        if artifact is not None:
            if _load(artifact, MAX_MODEL_BYTES) != blob:
                raise ValueError("輸出 ONNX 與重新折疊的位元組不符。")
            marked = sidecar(artifact)
            if (
                marked != receipt
                and (marked.is_symlink() or marked.exists())
                and canonical(_receipt(marked)) != canonical(row)
            ):
                raise ValueError("輸出的相鄰證書不符。")
    elif requested == "issue":
        _write_new([(receipt, _pretty(row))])
    else:
        marker = sidecar(artifact)
        if requested == "apply" and marker.resolve() == receipt.resolve():
            # The pre-issued certificate already occupies its final path.
            if marker.is_symlink() or canonical(_receipt(marker)) != canonical(row):
                raise ValueError("現有的相鄰證書不符。")
            _write_new([(artifact, blob)])
        else:
            _write_new([(marker, _pretty(row)), (artifact, blob)])
        receipt = marker
    p = row["certificate"]
    print(
        json.dumps(
            {
                "status": "verified"
                if requested == "verify"
                else "issued"
                if requested == "issue"
                else "written",
                "decision": "keep" if p["abstain"] else "update",
                "key": row["key"],
                "expanded_axes": sum(int(v != 0.0) for r in p["theta"] for v in r[:2]),
                "changed_tensors": len(row["changed_tensors"]),
                "input_sha256": row["input_sha256"],
                "output_sha256": row["output_sha256"],
                "receipt": str(receipt),
                "artifact": str(artifact) if artifact is not None else None,
            },
            ensure_ascii=False,
        )
    )


def main(argv=None):
    parser = argparse.ArgumentParser(description="離線人臉偵測框校正與純權重證書。")
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("list", help="列出相容的架構與權重布局")
    for cmd, desc in [
        ("run", "簽出、重算並輸出 ONNX 與相鄰證書"),
        ("issue", "只簽出 JSON 證書，不落地模型"),
        ("verify", "重算證書與選用的輸出 ONNX"),
        ("apply", "驗證現有證書後輸出 ONNX 與相鄰證書"),
    ]:
        p = sub.add_parser(cmd, help=desc, description=desc)
        p.add_argument("source", type=Path, help="唯一一份原始 FP32 ONNX")
        p.add_argument("--arch", required=True, help="架構或精確布局代號，請見 list")
        if cmd != "issue":
            p.add_argument(
                "--out",
                type=Path,
                required=cmd != "verify",
                help="輸出 ONNX，verify 時為待核對檔案",
            )
        if cmd != "run":
            p.add_argument(
                "--receipt",
                type=Path,
                required=cmd != "verify",
                help="JSON 證書，verify 可由 --out 自動取得",
            )
    args = parser.parse_args(argv)
    if args.command == "list":
        for family in sorted({f for _, f, _ in LAYOUTS.values()}):
            print(
                family,
                " ".join(sorted({k for k, f, _ in LAYOUTS.values() if f == family})),
            )
        print("clean 等同 yv2，僅檢查結構，不證明訓練來源。")
        return 0
    try:
        _run(args)
        return 0
    except (
        ArithmeticError,
        AssertionError,
        DecodeError,
        IndexError,
        KeyError,
        OSError,
        RuntimeError,
        TypeError,
        ValueError,
        onnx.checker.ValidationError,
    ) as e:
        print(f"拒絕執行 {type(e).__name__} {str(e)[:300]}", file=sys.stderr)
        return 2
