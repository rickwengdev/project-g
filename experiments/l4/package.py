"""Build a deterministic data-free transfer kit and verify it in a separate directory."""

import hashlib
import json
import subprocess
import sys
import tempfile
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile, ZipInfo

from .common import HERE, OUT, PROJECT, save
from .registry import FILES, LOCK


def build():
    package = PROJECT / "output/l4/project-g-transfer.zip"
    package.parent.mkdir(parents=True, exist_ok=True)
    entries = {
        "convert.py": (HERE / "convert.py").read_bytes(),
        "layouts.json": (OUT / "layouts.json").read_bytes(),
        "README.md": (HERE / "PORTABLE.md").read_bytes(),
        "requirements.txt": b"numpy==2.2.6\nonnx==1.24.0\n",
    }
    with ZipFile(package, "w") as z:
        for name, payload in entries.items():
            f = ZipInfo(name, (2026, 12, 21, 0, 0, 0))
            f.external_attr = 0o100644 << 16
            z.writestr(f, payload, compress_type=ZIP_DEFLATED)
    with tempfile.TemporaryDirectory() as folder, ZipFile(package) as z:
        for k in entries:
            (Path(folder) / k).write_bytes(z.read(k))
        dest = Path(folder) / "out.onnx"
        result = subprocess.check_output(
            [
                sys.executable,
                "-I",
                "convert.py",
                str(FILES["yunet"]),
                "--out",
                str(dest),
            ],
            cwd=folder,
            text=True,
        )
        sha = hashlib.sha256(dest.read_bytes()).hexdigest()
        if (
            sha != json.loads(result)["sha256"]
            or sha != json.loads(LOCK.read_text())["models"]["yunet"]["after"]["sha256"]
        ):
            raise ValueError("Unverified archive")
        alt = Path(folder) / "shift.onnx"
        subprocess.check_output(
            [
                sys.executable,
                "-I",
                "convert.py",
                str(FILES["yunet"]),
                "--mode",
                "shift",
                "--out",
                str(alt),
            ],
            cwd=folder,
        )
        shift_sha = hashlib.sha256(alt.read_bytes()).hexdigest()
        if (
            shift_sha
            != json.loads((OUT / "confirm_lock.json").read_text())["models"]["yunet"][
                "sha256"
            ]
        ):
            raise ValueError("Unverified center-only conversion")
    report = {
        "isolated_shift_sha256": shift_sha,
        "bytes": package.stat().st_size,
        "sha256": hashlib.sha256(package.read_bytes()).hexdigest(),
        "entry_hashes": {k: hashlib.sha256(v).hexdigest() for k, v in entries.items()},
        "isolated_yunet_sha256": sha,
    }
    save(OUT / "package.json", report)
    print(package, report["bytes"], report["sha256"])


if __name__ == "__main__":
    build()
