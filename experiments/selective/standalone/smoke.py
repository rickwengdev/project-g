"""Compare the isolated bundle with frozen cert APIs and native compilers."""

import argparse
import hashlib
import json
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path
from unittest.mock import patch

import numpy as np
import onnx
import scipy
from onnx import numpy_helper as nh

from .build import HERE, OUT, TOOL, WORK, weights

SYNTHETIC = {
    "clean": "yv2",
    "synthetic_slim": "check",
    "synthetic_v6": "m6n",
    "synthetic_v7": "y7s",
}


def _sha(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def _synthetic(original, dest, tag):
    from ..test_cert_compact import _synthetic as alter

    m = onnx.load(original, load_external_data=False)
    if tag == "clean":
        # Replace every learned value, retaining only decoder anchor constants.
        # This is a synthetic layout fixture. No clean-training output is read.
        rng = np.random.default_rng(739802)
        changed = 0
        for t in m.graph.initializer:
            if t.name in ("onnx::Mul_1589", "onnx::Mul_1620", "onnx::Mul_1651"):
                continue
            v = rng.normal(0, 0.01, tuple(t.dims)).astype("f")
            if t.name.endswith(".running_var"):
                v.fill(1)
            t.CopyFrom(nh.from_array(v, t.name))
            changed += 1
        if changed != 285:
            raise ValueError("Unexpected clean template")
    elif tag == "synthetic_slim":
        alter(m)
    elif tag == "synthetic_v6":
        by_name = {t.name: t for t in m.graph.initializer}
        for suffix in ("weight", "bias"):
            for op in ("cls_convs.0.conv", "cls_preds.0", "reg_preds.0"):
                t = by_name[f"detect.{op}.{suffix}"]
                values = np.zeros_like(nh.to_array(t))
                if suffix == "weight":
                    if op == "cls_convs.0.conv":
                        values[0, 0, 1, 1] = 1
                    elif op == "cls_preds.0":
                        values[0, 0] = 1
                elif op == "cls_preds.0":
                    values[0] = -4
                elif op == "reg_preds.0":
                    values[:4] = [1.2, 1, 0.8, 1]
                t.CopyFrom(nh.from_array(values, t.name))
    elif tag == "synthetic_v7":
        by_name = {t.name: t for t in m.graph.initializer}
        prefix = "model.104."
        for head, rows in [("m.0", [0]), ("m_kpt.0", [3, 24])]:
            weight = by_name[prefix + head + ".weight"]
            bias = by_name[prefix + head + ".bias"]
            w = np.zeros_like(nh.to_array(weight), dtype="d")
            b = np.zeros_like(nh.to_array(bias), dtype="d")
            for start in rows:
                w[start + 2, 1, 0, 0] = 0.03
                w[start + 4, 0, 0, 0] = 1
                w[start + 5, 0, 0, 0] = 0.5
                b[start : start + 6] = [0.35, 0, 0, 0, -4, 3]
            if head == "m.0":
                sh = nh.to_array(by_name[prefix + "ia.0.implicit"]).ravel()
                gain = nh.to_array(by_name[prefix + "im.0.implicit"]).ravel()
                w /= gain[:, None, None, None]
                b = b / gain - w[:, :, 0, 0] @ sh
            weight.CopyFrom(nh.from_array(w.astype("f"), weight.name))
            bias.CopyFrom(nh.from_array(b.astype("f"), bias.name))
    else:
        raise KeyError(tag)
    onnx.checker.check_model(m)
    dest.write_bytes(m.SerializeToString(deterministic=True))


def _reference(tag, source, folder):
    from .. import cert, cert_compact, cert_yv2, models, target
    from ..frontier import six, yv2

    key = SYNTHETIC.get(tag, tag)
    if tag in {"check", "full", "synthetic_slim"}:
        key = "slim1"
    adapter = {"yv2": cert_yv2, "slim1": cert_compact}.get(key, cert)
    m = onnx.load(source, load_external_data=False)
    t, proof = adapter.propose(key, m)
    if not adapter.verify(key, m, t, proof):
        raise ValueError("Reference could not verify")
    if not t.any():
        if tag in {"synthetic_v6", "synthetic_v7", "synthetic_slim"}:
            raise ValueError("Expected a forced nonzero check")
        return proof, _sha(source)
    dest = folder / "reference.onnx"
    if key == "slim1":
        with patch.object(target, "src", return_value=source):
            target.compile_graph(key, t, dest)
    elif key == "yv2":
        with patch.object(yv2, "source", return_value=source):
            yv2.compile_model(key, t, dest)
    elif tag == "synthetic_v6":
        with patch.object(six, "source", return_value=source):
            six.compile_model(key, t, dest)
    else:
        with patch.dict(models.FILES, {key: source}):
            models.compiled(key, t, dest)
    return proof, _sha(dest)


def isolated(tag, path, arch):
    with tempfile.TemporaryDirectory(dir=WORK) as tmp:
        d = Path(tmp)
        src = d / "source.onnx"
        if tag in SYNTHETIC:
            _synthetic(path, src, tag)
        else:
            shutil.copyfile(path, src)
        original = _sha(src)
        shutil.copyfile(TOOL, d / "face-cert.pyz")
        cmd = [
            sys.executable,
            "-I",
            "-B",
            "-c",
            (HERE / "isolate.py").read_text(),
            arch,
        ]
        process = subprocess.run(
            cmd, check=False, cwd=d, text=True, capture_output=True, timeout=150
        )
        if process.returncode != 0:
            raise RuntimeError(tag + " " + process.stdout + " " + process.stderr)
        result = json.loads(process.stdout)
        receipt = json.loads((d / "out.onnx.face-cert.json").read_text())
        proof, expected = _reference(tag, src, d)
        if receipt["certificate"] != proof:
            raise ValueError("Proof mismatch " + tag)
        if _sha(src) != original or result["input_sha256"] != original:
            raise ValueError("Source changed")
        if (
            result["sha256_recomputed"] != expected
            or _sha(d / "out.onnx") != expected
            or result["output_sha256"] != expected
        ):
            raise ValueError("Compiler mismatch " + tag)
        unchanged = expected == original
        if proof["abstain"] != unchanged:
            raise ValueError("Abstention mismatch")
        result.pop("artifact")
        result.pop("receipt")
        result.pop("sha256_recomputed")
        result.update(
            arch=arch,
            reference_proof_equal=True,
            native_compiler_bytes_equal=True,
            unchanged=unchanged,
            nodes=receipt["node_count"],
            layout_sha256=receipt["layout_sha256"],
        )
        return result


def smoke(student=False, only=None):
    from ..models import family

    WORK.mkdir(parents=True, exist_ok=True)
    paths = weights(student)
    paths.update({tag: paths[k] for tag, k in SYNTHETIC.items()})
    rows = {}
    for tag, path in paths.items():
        if only and tag not in only:
            continue
        if tag in {"slim1", "check", "full", "synthetic_slim"}:
            arch = "slim1"
        elif tag in {"yv2", "clean"}:
            arch = tag
        else:
            arch = family(SYNTHETIC.get(tag, tag)).lower()
        entry = isolated(tag, path, arch)
        rows[tag] = entry
        print(
            tag,
            entry["decision"],
            entry["expanded_axes"],
            entry["changed_tensors"],
            flush=True,
        )
    if only:
        return rows
    main = [
        r
        for k, r in rows.items()
        if k not in {"slim1", "check", "full", "yv2"} and k not in SYNTHETIC
    ]
    if len(main) != 27 or len({r["arch"] for r in main}) != 9:
        raise ValueError("Unexpected primary cohort")
    summary = {
        "bundle_sha256": _sha(TOOL),
        "versions": {
            "python": sys.version.split()[0],
            "onnx": onnx.__version__,
            "numpy": np.__version__,
            "scipy": scipy.__version__,
        },
        "main_models": len(main),
        "main_families": len({r["arch"] for r in main}),
        "main_updates": sum(not r["unchanged"] for r in main),
        "main_unchanged": sum(r["unchanged"] for r in main),
        "primary_expanded_axes": sum(r["expanded_axes"] for r in main),
        "cases": len(rows),
        "actual_student": "slim1" in rows,
        "synthetic_only": sorted(SYNTHETIC),
        "templates": ["check", "full"],
        "file_and_socket_guard": "CPython audit hooks, not an OS-level sandbox",
    }
    (OUT / "smoke.json").write_text(
        json.dumps({"summary": summary, "rows": rows}, indent=2, allow_nan=False) + "\n"
    )
    print(summary, flush=True)
    return rows


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--student", action="store_true")
    parser.add_argument("--only", nargs="+")
    args = parser.parse_args()
    smoke(args.student, args.only)
