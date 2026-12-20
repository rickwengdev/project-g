"""Executed in the Colab kernel. Only the uploaded experiment payload is unpacked."""

import importlib.util
import subprocess
import sys
import threading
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


# Forward child progress to the notebook stream. Inheriting file descriptors
# bypasses the Jupyter IOPub output hook and may look idle to a CLI client.
def forward(stream):
    for line in stream:
        print(line.rstrip(), flush=True)


command = [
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
]
with subprocess.Popen(
    command, cwd=target, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True
) as worker:
    reader = threading.Thread(target=forward, args=(worker.stdout,), daemon=True)
    reader.start()
    try:
        rc = worker.wait(timeout=1050)
    except subprocess.TimeoutExpired:
        worker.kill()
        worker.wait()
        raise
    reader.join(timeout=3)
    if rc:
        raise RuntimeError(f"Colab training process exited with status {rc}")
