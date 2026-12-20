"""Executed in the Colab kernel. Only the uploaded experiment payload is unpacked."""

import importlib.util
import subprocess
import sys
from pathlib import Path
from zipfile import ZipFile

packet = next(
    (p for p in [Path("/content/job.zip"), Path("/job.zip"), Path("job.zip")] if p.is_file()), None
)
if packet is None:
    raise FileNotFoundError("Job archive missing from runtime")
target = packet.resolve().parent / "projectg"
target.mkdir(exist_ok=True)
with ZipFile(packet) as z:
    if set(z.namelist()) != {"graph.py", "train.py", "inputs.json", "head.npz"}:
        raise ValueError("Unexpected file in job")
    for filename in z.namelist():
        (target / filename).write_bytes(z.read(filename))
if importlib.util.find_spec("onnx") is None:
    print("Installing ONNX in the ephemeral runtime", flush=True)
    subprocess.run(
        [sys.executable, "-m", "pip", "install", "--quiet", "--only-binary=:all:", "onnx==1.24.0"],
        check=True,
        timeout=160,
    )
print("Running bounded two-domain training", flush=True)
subprocess.run(
    [
        sys.executable,
        "-u",
        "train.py",
        "--batch",
        "4",
        "--steps",
        "256",
        "--search-n",
        "64",
        "--check-n",
        "128",
        "--max-seconds",
        "780",
    ],
    cwd=target,
    check=True,
    timeout=1050,
)
