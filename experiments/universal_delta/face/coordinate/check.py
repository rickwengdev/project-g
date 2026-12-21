"""Round-trip every packaged graph and compare all outputs on non-private input."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path
from tempfile import TemporaryDirectory
from zipfile import ZipFile

import numpy as np

from experiments.selective import fields, models
from experiments.selective.public import pg_models, pg_worker

from ...common import BASE, digest, read, save
from . import pack, prepare, transfer


def main():
    seal = read(prepare.REPORT / "portable.json")
    if digest(pack.OUTPUT) != seal["archive"]:
        raise ArithmeticError("Unbound archive")
    with TemporaryDirectory() as d:
        root = Path(d)
        with ZipFile(pack.OUTPUT) as z:
            if set(z.namelist()) != set(seal["files"]):
                raise ValueError("Unexpected members")
            for f, h in seal["files"].items():
                if Path(f).name != f:
                    raise ValueError("Not a module")
                p = root / f
                p.write_bytes(z.read(f))
                if digest(p) != h:
                    raise ValueError("Unexpected bytes")
        sys.path.insert(0, str(root))
        try:
            import coordinate as standalone
        finally:
            sys.path.pop(0)
        if standalone.records() != transfer.records():
            raise ValueError("Unexpected entries")
        images = [fields.generate(2), next(prepare.responses.images("real"))[1]]
        result = {}
        for k, spec in transfer.records().items():
            cmd = [sys.executable, "-B", "-s", "-E", "coordinate.py"]
            target = root / (k + ".onnx")
            source = models.FILES[k]
            subprocess.run(
                [*cmd, "apply", source, target],
                cwd=root,
                capture_output=True,
                check=True,
            )
            subprocess.run(
                [*cmd, "verify", source, target],
                cwd=root,
                capture_output=True,
                check=True,
            )
            if digest(target) != spec["output"]:
                raise ValueError("Graph mismatch")
            m, _ = pg_worker.session(str(target), False)
            number = 0
            for im in images:
                blob, scale = standalone.inputs(k, im)
                canvas, geometry = pg_models.center(im)
                np.testing.assert_array_equal(
                    blob, pg_models.blob(canvas, spec["mode"], geometry)
                )
                raw = m.run(None, {m.get_inputs()[0].name: blob})
                expected = transfer.boxes(
                    k, raw, transfer.layout.geometry(geometry, spec["recipe"])
                )
                actual = standalone.boxes(k, raw, scale)
                np.testing.assert_array_equal(actual, expected)
                number += len(actual)
            del m
            result[k] = {"sha256": spec["output"], "rows": number}
            target.unlink()
            print(k, number, flush=True)
        f = root / "synthetic.png"
        fields.cv2.imwrite(str(f), images[0])
        for key in ("yunet", "yolo8n", "y7", "scrfd05"):
            proc = subprocess.run(
                [
                    str(BASE / "face"),
                    "detect",
                    str(f),
                    "--backbone",
                    key,
                    "--variant",
                    "delta-grid",
                    "--threshold",
                    ".05",
                ],
                capture_output=True,
                check=True,
                text=True,
                timeout=90,
            )
            rows = json.loads(proc.stdout)
            if "box_xyxy" not in proc.stdout and rows:
                raise ValueError("App output")
            result[key]["cli"] = len(rows)
        save(
            prepare.REPORT / "verified_kit.json",
            {"bundle": seal["archive"], "models": result, "code": digest(__file__)},
        )
        print("complete", len(result))


if __name__ == "__main__":
    main()
