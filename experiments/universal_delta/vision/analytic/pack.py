"""Build and evaluate the standalone, data-free classifier compression CLI."""

from __future__ import annotations

import hashlib
import json
import subprocess
import sys
from pathlib import Path
from tempfile import TemporaryDirectory
from zipfile import ZIP_DEFLATED, ZipFile, ZipInfo

from ...common import BASE, DATA, HERE, digest, save
from . import launch

OUT = BASE / "output/universal_delta/weight-only.zip"


def package():
    source = {
        k: (HERE / k).read_bytes()
        for k in ["ambiguity.py", "solver.py", "prior.py", "semantic.py"]
    }
    source.update(
        {k: (launch.PATH / k).read_bytes() for k in ["analytic_op.py", "controls.py"]}
    )
    source["compress.py"] = (launch.PATH / "deploy.py").read_bytes()
    source["surgery.py"] = (launch.PATH.parent / "internal/surgery.py").read_bytes()
    source["README.md"] = (launch.PATH / "PORTABLE.md").read_bytes()
    source["sources.json"] = json.dumps(launch.SOURCES["weights"], indent=2).encode()
    source["checkpoints.json"] = json.dumps(
        {k: v[2] for k, v in launch.SOURCES["weights"].items()}, indent=2
    ).encode()
    with ZipFile(OUT, "w", ZIP_DEFLATED) as z:
        for k, b in source.items():
            if k.endswith(".py"):
                compile(b, k, "exec")
            pin = ZipInfo(k, (2026, 12, 21, 0, 0, 0))
            pin.compress_type = ZIP_DEFLATED
            z.writestr(pin, b)
    return {k: hashlib.sha256(v).hexdigest() for k, v in source.items()}


def verify():
    files = package()
    with TemporaryDirectory() as tmp:
        d = Path(tmp)
        with ZipFile(OUT) as z:
            if z.testzip() or set(z.namelist()) != set(files):
                raise ValueError("Archive error")
            for f in files:
                p = d / f
                p.write_bytes(z.read(f))
                if digest(p) != files[f]:
                    raise ValueError("Wrong source")

        def run(*args, refused=False):
            result = subprocess.run(
                [sys.executable, "-B", "-s", *args],
                cwd=d,
                capture_output=True,
                text=True,
                check=False,
                timeout=180,
            )
            if refused:
                if not result.returncode or "Refuse to overwrite" not in result.stderr:
                    raise ValueError("Write protection failed")
            elif result.returncode:
                raise ValueError(result.stderr[-550:])
            return result.stdout.strip()

        assert len(run("compress.py", "list").splitlines()) == 8
        rows = []
        for name, method in (
            ("mobilenet_v3_large", "analytic"),
            ("mobilenet_v3_large", "half"),
            ("mobilenet_v3_small", "udfc"),
            ("mobilenet_v3_small", "analytic"),
        ):
            k = DATA / Path(launch.SOURCES["weights"][name][0]).name
            p = name + method + ".pth"
            args = ("compress.py", "compress", k, p, "--method", method)
            info = json.loads(run(*args))
            report = json.loads(
                run(
                    "-c",
                    f"""import torch,compress,json
torch.set_num_threads(1)
m=compress.load({p!r})
with torch.no_grad():
 y=m(torch.zeros((1,3,224,224)))
 assert y.shape==(1,1000) and torch.isfinite(y).all()
print(json.dumps({{"shape":list(y.shape),"params":sum(b.numel() for b in m.parameters())}}))""",
                )
            )
            assert (
                report["params"] == info["parameters_after"] < info["parameters_before"]
            )
            rows.append({**info, **report})
            if len(rows) == 1:
                run(*args, refused=True)
            print(name, method, report, flush=True)
    save(
        launch.REPORT / "portable.json",
        {
            "bundle": digest(OUT),
            "checkpoints": rows,
            "files": files,
            "bytes": OUT.stat().st_size,
            "protect_original": True,
            "scope": "Separate Python processes. Real pinned release weights, reload and evaluate on a single zero input. This is an integration test, not the task evaluation.",
        },
    )


if __name__ == "__main__":
    verify()
