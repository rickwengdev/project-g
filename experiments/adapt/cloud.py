"""Isolated T4 training from source statistics. Never upload images, ONNX or private files."""

import json
import os
import subprocess
import time
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile

import numpy as np

from experiments.colab.controlled_run import invoke
from experiments.l4.common import save
from experiments.l4.registry import FILES as MODELS
from experiments.robust.data import digest

HERE = Path(__file__).resolve().parent
OUT = HERE.parents[1] / "reports/adapt"
ROOT = HERE.parents[1] / "data/adapt"


def prepare():
    if (OUT / "training.json").exists() or (OUT / "freeze.json").exists():
        raise FileExistsError("Already trained")
    parts = {}
    hashes = {}
    for k in sorted(set(MODELS) - {"y5p"}):
        f = ROOT.parent / "l4/rotation" / k / "anonymous.npz"
        h = digest(f)
        if h != json.loads((f.parent / "fit.json").read_text())["input_sha256"]:
            raise ValueError(k)
        hashes[k] = h
        with np.load(f, allow_pickle=False) as tab:
            for d in ("wider", "ufdd"):
                a = tab[d]
                if not np.isfinite(a).all() or a.shape[1] != 9:
                    raise ValueError(k)
                parts[k + "_" + d] = a
    np.savez_compressed(ROOT / "anonymous.npz", **parts)
    save(OUT / "source_stats.json", hashes)


def run():
    folder = ROOT / f"adapt-{int(time.time())}"
    folder.mkdir(mode=0o700)
    packet = folder / "job.zip"
    with ZipFile(packet, "w", ZIP_DEFLATED) as f:
        f.write(HERE / "learn.py", "learn.py")
        f.write(ROOT / "anonymous.npz", "anonymous.npz")
    template = (HERE.parent / "colab/remote.py").read_text()
    body = template[: template.index("if importlib.util.find_spec")].replace(
        '{"graph.py", "train.py", "inputs.json", "head.npz"}',
        '{"learn.py","anonymous.npz"}',
    )
    body += template[
        template.index("def forward(stream)") : template.index("command = [")
    ]
    body += (
        'command = [sys.executable,"-u","learn.py"]\n'
        + template[template.index("with subprocess.Popen(") :]
    )
    script = folder / "remote.py"
    script.write_text(body)
    os.environ.update(COLAB_CLI_ASSIGN_RETRIES="0", COLAB_CLI_REQUEST_TIMEOUT="100")
    name = folder.name

    def retry(*args, **kw):
        for i in range(3):
            try:
                return invoke(*args, **kw)
            except subprocess.SubprocessError:
                if i == 2:
                    raise
                time.sleep(3)

    with (folder / "before.txt").open("w") as f:
        invoke("usage", stdout=f)
    if "Active assignments: 0" not in (folder / "before.txt").read_text():
        raise RuntimeError("Another runtime active")
    invoke("new", "--gpu", "T4", "-s", name)
    try:
        retry("upload", "-s", name, packet, "job.zip")
        invoke("exec", "-s", name, "-f", script, "--timeout", "300", timeout=350)
        target = folder / "result.json"
        retry("download", "-s", name, "projectg/result.json", target)
        result = json.loads(target.read_text())
        if (
            result["input_sha256"] != digest(ROOT / "anonymous.npz")
            or result["steps"] != 160
            or result["device"] != "cuda"
        ):
            raise ValueError("Bad receipt")
        result["fit_sha256"] = digest(HERE / "learn.py")
        save(OUT / "training.json", result)
    finally:
        retry("stop", "-s", name)
        with (folder / "after.txt").open("w") as f:
            retry("usage", stdout=f)
        print("inactive", "Active assignments: 0" in (folder / "after.txt").read_text())


if __name__ == "__main__":
    prepare()
    run()
