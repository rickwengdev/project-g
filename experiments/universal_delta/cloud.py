"""Small Colab transfers with integrity checks and scoped session cleanup.

Only explicit packet launches are supported. The worker receives exactly the
bytes already pinned by the relevant study. Parts avoid the CLI's short
per-write timeout on slow connections.
"""

import hashlib
import json
import os
import subprocess
import sys
import textwrap
import time
from pathlib import Path
from zipfile import ZipFile

from experiments.selective import runtime
from experiments.selective.common import ROOT, digest

DATA = ROOT.parent / "universal_delta"
HERE = Path(__file__).resolve().parent


def prepare(folder, chunk=262144, prefix_name=""):
    packet = folder / "job.zip"
    remote = folder / "remote.py"
    content = packet.read_bytes()
    src = remote.read_text()
    if digest(packet) not in src or len(content) > 20_000_000:
        raise ValueError("Unpinned or unexpectedly large packet")
    with ZipFile(packet) as z:
        if z.testzip() is not None or any(Path(f).name != f for f in z.namelist()):
            raise ValueError("Malformed packet")
    parts = []
    for i in range(0, len(content), chunk):
        blob = content[i : i + chunk]
        name = f"{prefix_name}block-{len(parts):03d}.bin"
        (folder / name).write_bytes(blob)
        parts.append((name, hashlib.sha256(blob).hexdigest()))
    prefix = f"""from pathlib import Path
import hashlib
blocks={parts!r}
location=next(root for root in (Path("/content"),Path("/"),Path(".")) if (root/blocks[0][0]).is_file())
with (location/"job.zip").open("wb") as pkt:
    for name,expected in blocks:
        raw=(location/name).read_bytes()
        if hashlib.sha256(raw).hexdigest()!=expected:
            raise ValueError("Part mismatch")
        pkt.write(raw)
"""
    # The notebook might outlive a disconnected client. A second connection
    # can safely execute this file again without launching a duplicate fit.
    mark = "status-" + digest(packet)[:16] + ".txt"
    code = (
        prefix
        + f"""
status_file=location/{mark!r}
if not status_file.exists():
    with status_file.open("x") as flag:
        flag.write("running")
    try:
{textwrap.indent(src, "        ")}
    except BaseException:
        status_file.write_text("failed")
        raise
    else:
        status_file.write_text("complete")
else:
    print("Already registered",status_file.read_text(),flush=True)
"""
    )
    compile(code, "split_remote.py", "exec")
    dest = folder / "split_remote.py"
    dest.write_text(code)
    return parts, dest


def execute(folder, tag, script, seconds):
    """Rejoin a dropped execution using a marker scoped to the pinned packet."""
    mark = "status-" + digest(folder / "job.zip")[:16] + ".txt"
    deadline = time.monotonic() + seconds + 620

    def query():
        try:
            runtime.cli(
                "download",
                "-s",
                tag,
                mark,
                folder / mark,
                stdout=subprocess.DEVNULL,
                timeout=70,
            )
            return (folder / mark).read_text().strip()
        except (OSError, subprocess.SubprocessError):
            return ""

    previously_started = False
    for attempt in range(4):
        if time.monotonic() >= deadline:
            break
        log = folder / f"progress{attempt}.log"
        cmd = [
            "colab",
            "exec",
            "-s",
            tag,
            "-f",
            str(script),
            "--timeout",
            str(seconds + 480),
        ]
        off = 0
        with (
            log.open("w") as f,
            subprocess.Popen(
                cmd, stdin=subprocess.DEVNULL, stdout=f, stderr=subprocess.STDOUT
            ) as proc,
        ):
            while True:
                try:
                    proc.wait(timeout=8)
                except subprocess.TimeoutExpired:
                    pass
                with log.open(errors="replace") as content:
                    content.seek(off)
                    raw = content.read()
                    off = content.tell()
                for line in raw.splitlines():
                    if line.startswith('{"'):
                        print(line[:420], flush=True)
                if proc.poll() is not None:
                    break
                if (
                    "RuntimeError: Connection was lost." in raw
                    or time.monotonic() > deadline
                ):
                    # Only our failed local CLI child. This does not stop the VM.
                    proc.terminate()
                    try:
                        proc.wait(timeout=12)
                    except subprocess.TimeoutExpired:
                        proc.kill()
                        proc.wait()
                    break
        state = query()
        if state == "complete":
            return None
        if state == "failed":
            return RuntimeError("Remote worker failed")
        previously_started = previously_started or state == "running"
        while previously_started and time.monotonic() < deadline:
            time.sleep(35)
            state = query()
            if state == "complete":
                return None
            if state == "failed":
                return RuntimeError("Remote worker failed")
        print("Reconnecting to", tag, attempt + 1, flush=True)
    return TimeoutError("No terminal receipt before the bounded worker deadline")


def run(folder, tag, outputs, seconds, devices=("L4",), *, continuation=None):
    folder = Path(folder).resolve()
    if not folder.is_relative_to(ROOT.resolve()) and not folder.is_relative_to(
        DATA.resolve()
    ):
        raise ValueError("Expected a local experiment directory")
    if not tag.startswith(("wider-", "delta-", "heavy-")) or tag != folder.name:
        raise ValueError("Session name must be the enclosing study directory")
    if any((folder / o).exists() or Path(o).name != o for o in outputs):
        raise ValueError("A file already exists or a path is invalid")
    stages = [(folder, outputs, seconds, *prepare(folder))]
    if continuation is not None:
        # The primary outputs are downloaded before a second, disjoint,
        # pinned study may read the existing benchmark images.
        second = folder / "substudy"
        names, budget = continuation
        if second.resolve().parent != folder or any(
            Path(f).name != f or f in outputs or (second / f).exists() for f in names
        ):
            raise ValueError("Unrecognized companion output")
        with ZipFile(folder / "job.zip") as a, ZipFile(second / "job.zip") as b:
            if set(a.namelist()) & set(b.namelist()):
                raise ValueError("Companion cannot modify the primary programs")
        stages.append((second, names, budget, *prepare(second, prefix_name="next-")))

    os.environ.update(COLAB_CLI_REQUEST_TIMEOUT="240")

    def usage(name):
        p = folder / ("lease_" + name + ".txt")
        with p.open("w") as f:
            runtime.retry("usage", stdout=f)
        if "Active assignments: 0" not in p.read_text():
            raise RuntimeError("Unexpected active runtime")

    usage("start")
    for i, device in enumerate(devices):
        try:
            runtime.cli("new", "--gpu", device, "-s", tag)
            break
        except subprocess.CalledProcessError:
            if i + 1 == len(devices):
                raise
            usage("fallback" + str(i))
    failure = None
    try:
        for root, expected, time_limit, parts, script in stages:
            if failure is not None:
                break
            for i, (name, h) in enumerate(parts):
                if digest(root / name) != h:
                    raise ValueError("Local buffer changed")
                runtime.retry("upload", "-s", tag, root / name, name, timeout=360)
                print("sent", i + 1, len(parts), flush=True)
            failure = execute(root, tag, script, time_limit)
            for item in expected:
                runtime.retry(
                    "download", "-s", tag, "projectg/" + item, root / item, timeout=1020
                )
    finally:
        runtime.retry("stop", "-s", tag)
        usage("end")
        print("session released", tag, flush=True)
    return failure


def launch_public(shard):
    from experiments.selective.public import catalog, job, results

    snap = catalog.freeze()
    keys = catalog.selection(snap, None, shard)
    todo = job.plan(snap, keys, True)["todo"]
    if not todo:
        print("No missing public pairs")
        return
    folder = job.pack(snap, todo, boxes=True, limit=2500)
    info = json.loads((folder / "packet.json").read_text())
    if info["packet_sha256"] != digest(folder / "job.zip") or info[
        "remote_sha256"
    ] != digest(folder / "remote.py"):
        raise ValueError("Modified public packet")
    failure = run(folder, folder.name, ["results.zip"], info["limit"])
    results.ingest(folder)
    if failure:
        raise RuntimeError("Some pairs not completed") from failure


def launch(
    name, files, command, outputs, seconds, packages=("onnx==1.24.0",), devices=("L4",)
):
    tag = f"delta-{name}-{int(time.time())}"
    out = DATA / "jobs" / tag
    out.mkdir(mode=0o700, parents=True)
    runtime.pack(out, files, command, seconds, packages)
    print("launch", name, out, digest(out / "job.zip"), flush=True)
    failure = run(out, tag, outputs, seconds, devices)
    if failure:
        raise failure
    return out


if __name__ == "__main__":
    launch_public(sys.argv[1])
