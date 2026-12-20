"""One isolated, bounded CLI job. Download verified results before leaving the session."""

import json
import os
import subprocess
import sys
import time

from .benchmark import verify
from .panels import HERE, ROOT, digest


def invoke(*args, stdout=None, timeout=260):
    return subprocess.run(
        ["colab", *map(str, args)], stdout=stdout, stdin=subprocess.DEVNULL, check=True, timeout=timeout
    )


def run(arm):
    options = {"fixed": ["--fixed-topology"], "nodistill": ["--fixed-topology", "--no-distill"]}[arm]
    verify()
    session = f"g-{arm}-{int(time.time())}"
    workspace = ROOT / session
    workspace.mkdir(mode=0o700)
    script = workspace / "remote.py"
    body = (HERE / "remote.py").read_text()
    marker = "with subprocess.Popen("
    if body.count(marker) != 1:
        raise ValueError("Expected one child process")
    script.write_text(body.replace(marker, f"command.extend({options!r})\n" + marker))
    os.environ.update(COLAB_CLI_ASSIGN_RETRIES="0", COLAB_CLI_REQUEST_TIMEOUT="100")
    with (workspace / "before.txt").open("w") as f:
        invoke("usage", stdout=f)
    if "Active assignments: 0" not in (workspace / "before.txt").read_text():
        raise RuntimeError("Another runtime active")
    invoke("new", "--gpu", "T4", "-s", session)
    try:
        (ROOT / f"latest-{arm}").write_text(session + "\n")
        invoke("upload", "-s", session, ROOT / "job.zip", "job.zip")
        invoke("exec", "-s", session, "-f", script, "--timeout", "1150", timeout=1210)
        for name in ["result.json", "student.onnx"]:
            for i in range(3):
                temp = workspace / (name + ".partial")
                try:
                    invoke("download", "-s", session, "projectg/" + name, temp, timeout=340)
                    if name == "result.json":
                        report = json.loads(temp.read_text())
                        if (
                            report["steps"] != 256
                            or report["dilation"] != [1, 1, 1]
                            or report["nonlinear_distillation"] != (arm == "fixed")
                        ):
                            raise ValueError("Control mismatch")
                    elif digest(temp) != report["onnx_sha256"]:
                        raise ValueError("Model hash mismatch")
                    temp.replace(workspace / name)
                    break
                except (ValueError, subprocess.SubprocessError):
                    if i == 2:
                        raise
                    time.sleep(3)
        print("Verified", arm, report["onnx_sha256"], flush=True)
    finally:
        for i in range(3):
            try:
                invoke("stop", "-s", session)
                break
            except subprocess.SubprocessError:
                if i == 2:
                    raise
                time.sleep(3)
        with (workspace / "after.txt").open("w") as f:
            invoke("usage", stdout=f)
        print((workspace / "after.txt").read_text(), flush=True)


if __name__ == "__main__":
    run(sys.argv[1])
