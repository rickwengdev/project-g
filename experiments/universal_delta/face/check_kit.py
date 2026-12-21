"""Clean-directory import and deployment validation for the standalone bundle."""

import hashlib
import json
import subprocess
import sys
from pathlib import Path
from tempfile import TemporaryDirectory
from zipfile import ZipFile

from experiments.selective import models
from experiments.selective.heavy import models as large

from ..common import digest, read, save
from . import calibrate as cal
from .package import OUTPUT


def main():
    p = OUTPUT / "project-g-delta.zip"
    manifest = read(cal.REPORT / "kit.json")
    if manifest["bundle"] != digest(p):
        raise ValueError("Different archive")
    with TemporaryDirectory() as root:
        root = Path(root)
        with ZipFile(p) as z:
            if set(z.namelist()) != set(manifest["files"]):
                raise ValueError("Unexpected file")
            for name, h in manifest["files"].items():
                data = z.read(name)
                if Path(name).name != name or hashlib.sha256(data).hexdigest() != h:
                    raise ValueError("Modified file")
                (root / name).write_bytes(data)

        def run(*args, reject=False):
            r = subprocess.run(
                [sys.executable, "-B", "-E", "-s", *args],
                cwd=root,
                capture_output=True,
                text=True,
                check=False,
                timeout=150,
            )
            if reject:
                if not r.returncode or not (
                    "Refusing to overwrite" in r.stderr
                    or "Unrecognized source" in r.stderr
                ):
                    raise ValueError("Expected refusal")
            elif r.returncode:
                raise RuntimeError(r.stderr[-800:])
            return r.stdout.strip()

        run(
            "-c",
            "import solver,trust,compress,subsets,xywh,ambiguity,prior; import numpy as np; assert abs(trust.solve([[1]],[[3]],[[[2]]],[[0]],.09).delta[0]-.3)<1.e-5",
        )
        checks = {
            "example": run("example.py"),
            "pytorch": run("example_torch.py").splitlines(),
            "ranking": run("example_ranking.py"),
            "models": len(run("patch.py", "list").splitlines()),
            "verified": [],
        }
        catalog = read(root / "rules.json")["models"]
        for i, k in enumerate(sorted(catalog)):
            old = (large.source(k) if k in large.KEYS else models.FILES[k]).resolve()
            out = root / (k + ".onnx")
            row = json.loads(run("patch.py", "apply", old, out))
            if row["original"] != digest(old) or catalog[k]["output"] != digest(out):
                raise ValueError(k)
            run("patch.py", "verify", old, out)
            if i == 0:
                run("patch.py", "apply", old, out, reject=True)
                run("patch.py", "apply", out, root / "double.onnx", reject=True)
            checks["verified"].append(k)
            out.unlink()
        checks["rejects_repeat_and_overwrite"] = True
        checks["bundle"] = digest(p)
        save(cal.REPORT / "portable_check.json", checks)
        print(checks)


if __name__ == "__main__":
    main()
