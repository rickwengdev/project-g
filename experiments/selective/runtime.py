"""Bounded, exclusive Colab worker jobs with download receipts and guaranteed cleanup."""

import os
import subprocess
import time
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile

from .common import HERE, ROOT, digest


def cli(*args, stdout=None, timeout=260):
    return subprocess.run(
        ["colab", *map(str, args)],
        stdin=subprocess.DEVNULL,
        stdout=stdout,
        check=True,
        timeout=timeout,
    )


def retry(*args, **kwargs):
    for i in range(3):
        try:
            return cli(*args, **kwargs)
        except subprocess.SubprocessError:
            if i == 2:
                raise
            time.sleep(4)


def pack(folder, files, command, limit, packages):
    packet = folder / "job.zip"
    with ZipFile(packet, "w", ZIP_DEFLATED) as z:
        for name, src in files.items():
            if Path(name).name != name:
                raise ValueError("Bad archive entry")
            z.writestr(name, src.read_bytes() if isinstance(src, Path) else src)
    template = (HERE.parent / "colab/remote.py").read_text()
    code = template[: template.index("with ZipFile(packet) as z:")]
    code += f"""import hashlib
if hashlib.sha256(packet.read_bytes()).hexdigest()!={digest(packet)!r}:
    raise ValueError('Packet changed')
with ZipFile(packet) as z:
    for name in z.namelist():
        assert Path(name).name==name
        (target/name).write_bytes(z.read(name))
subprocess.run([sys.executable,'-m','pip','install','--disable-pip-version-check','--only-binary=:all:','--quiet',*{packages!r}],timeout=320,check=True)
"""
    code += template[
        template.index("def forward(stream)") : template.index("command = [")
    ]
    code += f'command = [sys.executable,"-u",*{command!r}]\n'
    code += template[template.index("with subprocess.Popen(") :].replace(
        "timeout=1050", f"timeout={limit}"
    )
    (folder / "remote.py").write_text(code)
    return packet


def job(
    tag,
    files,
    command,
    outputs,
    *,
    devices=("L4", "T4"),
    limit=3700,
    packages=("onnx==1.24.0",),
):
    name = f"sel-{tag}-{int(time.time())}"
    folder = ROOT / "jobs" / name
    folder.mkdir(mode=0o700, parents=True)
    packet = pack(folder, files, command, limit, packages)
    print("packet", name, packet.stat().st_size, digest(packet), flush=True)
    os.environ.update(COLAB_CLI_ASSIGN_RETRIES="0", COLAB_CLI_REQUEST_TIMEOUT="240")

    def usage(tag):
        p = folder / (tag + ".txt")
        with p.open("w") as f:
            retry("usage", stdout=f)
        text = p.read_text()
        if "Active assignments: 0" not in text:
            raise RuntimeError("Another runtime active")

    usage("before")
    for i, device in enumerate(devices):
        try:
            cli("new", "--gpu", device, "-s", name)
            break
        except subprocess.CalledProcessError:
            if i + 1 == len(devices):
                raise
            usage(f"fallback{i}")
    try:
        retry("upload", "-s", name, packet, "job.zip", timeout=800)
        try:
            cli(
                "exec",
                "-s",
                name,
                "-f",
                folder / "remote.py",
                "--timeout",
                limit + 480,
                timeout=limit + 550,
            )
        finally:
            for item in outputs:
                retry(
                    "download",
                    "-s",
                    name,
                    "projectg/" + item,
                    folder / item,
                    timeout=750,
                )
    finally:
        retry("stop", "-s", name)
        usage("after")
        print("session released", name, flush=True)
    return folder
