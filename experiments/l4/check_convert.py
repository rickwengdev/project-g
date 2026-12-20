"""Check every contract, recompile hashes, and exercise a modified checkpoint."""

import json
import sys
import tempfile
from pathlib import Path

import onnx
from onnx import numpy_helper as nh

from .common import OUT, save
from .convert import compile_bytes, load
from .registry import FILES, LOCK


def run(catalog=False):
    if catalog:
        from .recipes import generate

        generate()
    report = {}
    confirmed = json.loads((OUT / "confirm_lock.json").read_text())["models"]
    shift = {}
    state = json.loads(LOCK.read_text())
    for key, src in FILES.items():
        _blob, record = compile_bytes(src)
        expected = state["models"][key]
        assert record["input"] == expected["before"]["sha256"]
        assert record["sha256"] == expected["after"]["sha256"], key
        assert sorted(record["changed"]) == sorted(expected["changed"])
        report[key] = record["sha256"]
        if key in confirmed:
            _, alt = compile_bytes(src, "shift")
            assert alt["sha256"] == confirmed[key]["sha256"], key
            shift[key] = alt["sha256"]
        print(key, record["sha256"][:8], flush=True)
    with tempfile.TemporaryDirectory() as name:
        # This perturbation tests the converter API only; it does not count as a model.
        m = load(FILES["yunet"])
        w = m.graph.initializer[0]
        a = nh.to_array(w).copy()
        a.ravel()[0] += 0.0001
        w.CopyFrom(nh.from_array(a, w.name))
        p = Path(name) / "check.onnx"
        onnx.save(m, p)
        _, r = compile_bytes(p)
        assert r["layout"] == "yunet" and r["sha256"] != report["yunet"]
    save(
        OUT / "portable.json",
        {"matches": report, "shift": shift, "synthetic_compatibility_test": True},
    )


if __name__ == "__main__":
    run("--catalog" in sys.argv)
