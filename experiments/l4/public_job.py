"""Evaluate both locked graphs on public WIDER val. No private or blind inputs."""

import json
import os
import subprocess
import time
from zipfile import ZIP_DEFLATED, ZipFile

import onnx

from experiments.colab.controlled_run import invoke
from experiments.direction.assets import MODELS
from experiments.frontier.assets import SPEC
from experiments.robust.data import digest
from fetch import FILES as LOCAL

from . import anchors, distance, distribution
from .build import verify
from .common import HERE, OUT, PROJECT, ROOT, save
from .registry import FILES, LOCK, path


def pack(folder, state):
    job = folder / "job.zip"
    spec = {"val": LOCAL["data/val.zip"], "models": {}}
    order = [
        "y5n",
        "yolo5m",
        "y5p",
        "yolo11s",
        "scrfd10",
        "yolo8n",
        "y7s",
        "yolo12s",
        "yunet",
        "retina50",
    ]
    order += sorted(set(FILES) - set(order))
    with ZipFile(job, "w", ZIP_DEFLATED) as z:
        for k in order:
            item = state["models"][k]
            family = item["adapter"]
            url = None
            entry = {
                "adapter": family,
                "base": item["before"]["sha256"],
                "zero": item["after"]["sha256"],
                "changed": item["changed"],
            }
            if family == "anchors":
                entry["anchors"] = anchors.anchors_for(k).tolist()
                if k == "y5p":
                    parent = onnx.load(FILES["yolo5m"])
                    model = onnx.load(FILES[k])
                    tensors = {v.name: v for v in parent.graph.initializer}
                    for v in model.graph.initializer:
                        if v == tensors.get(v.name):
                            name = v.name
                            v.Clear()
                            v.name = name
                    z.writestr("thin.onnx", model.SerializeToString())
                else:
                    url = (
                        MODELS["yolo5m"][0] if k == "yolo5m" else anchors.source_url(k)
                    )
            elif family == "distribution":
                url = distribution.ASSETS[k][0]
            elif k == "scrfd05":
                entry["archive"] = LOCAL["data/buffalo_sc.zip"]
            elif k in distance.EXTRA:
                url = distance.URL + distance.EXTRA[k][0]
            elif k == "yunet":
                entry["adapter"] = k
                url = LOCAL["models/yunet.onnx"][0]
            else:
                if k == "retina50":
                    entry["adapter"] = k
                url = SPEC[k]["url"]
            entry["url"] = url
            spec["models"][k] = entry
            if digest(path(k)) != entry["zero"]:
                raise ValueError(k)
            m = onnx.load(path(k))
            params = {v.name: v for v in m.graph.initializer}
            for i, name in enumerate(entry["changed"]):
                z.writestr(f"{k}_{i}.pb", params[name].SerializeToString())
        z.writestr("public.json", json.dumps(spec))
        z.write(HERE / "public_worker.py", "public_worker.py")
        for f in (PROJECT / "data/frontier").glob("wider*val.mat"):
            if digest(f) != SPEC[f.name]["sha256"]:
                raise ValueError(f.name)
            z.write(f, f.name)
        source = (HERE.parent / "frontier/wider_ap.py").read_text()
        source = (
            source[: source.index("from engine")]
            + "from pathlib import Path as path\n\n"
            + source[source.index("LEVELS =") : source.index("def cached(")]
        )
        z.writestr("local_wider.py", source)
    template = (HERE.parent / "colab/remote.py").read_text()
    prelude = template[: template.index("with ZipFile(packet) as z:")]
    prelude += """import hashlib
if hashlib.sha256(packet.read_bytes()).hexdigest()!=DIGEST:
    raise ValueError("Packet changed")
with ZipFile(packet) as z:
    for key in z.namelist():
        assert Path(key).name==key
        (target/key).write_bytes(z.read(key))
subprocess.run([sys.executable,"-m","pip","install","--quiet","--only-binary=:all:","--disable-pip-version-check","onnx==1.24.0","onnxruntime-gpu==1.32.0"],check=True,timeout=210)
""".replace("DIGEST", repr(digest(job)))
    prelude += template[
        template.index("def forward(stream)") : template.index("command = [")
    ]
    prelude += 'command = [sys.executable,"-u","public_worker.py"]\n' + template[
        template.index("with subprocess.Popen(") :
    ].replace("timeout=1050", "timeout=2300")
    script = folder / "remote.py"
    script.write_text(prelude)
    print("packet", job.stat().st_size, digest(job), flush=True)
    return job, script


def run():
    state = verify()
    folder = ROOT / f"wider-{int(time.time())}"
    folder.mkdir(mode=0o700)
    name = folder.name
    packet, script = pack(folder, state)
    os.environ.update(COLAB_CLI_ASSIGN_RETRIES="0", COLAB_CLI_REQUEST_TIMEOUT="110")
    with (folder / "before.txt").open("w") as f:
        invoke("usage", stdout=f)
    if "Active assignments: 0" not in (folder / "before.txt").read_text():
        raise RuntimeError("Another runtime active")
    try:
        invoke("new", "--gpu", "L4", "-s", name)
    except subprocess.CalledProcessError:
        with (folder / "fallback.txt").open("w") as f:
            invoke("usage", stdout=f)
        if "Active assignments: 0" not in (folder / "fallback.txt").read_text():
            raise
        invoke("new", "--gpu", "T4", "-s", name)
    try:
        invoke("upload", "-s", name, packet, "job.zip", timeout=320)
        try:
            invoke("exec", "-s", name, "-f", script, "--timeout", "2640", timeout=2700)
        finally:
            for i in range(3):
                try:
                    invoke(
                        "download",
                        "-s",
                        name,
                        "projectg/wider.json",
                        folder / "result.json",
                    )
                    report = json.loads((folder / "result.json").read_text())
                    save(
                        OUT / "public.json",
                        {
                            "lock": digest(LOCK),
                            "packet": digest(packet),
                            "models": report,
                        },
                    )
                    break
                except (subprocess.SubprocessError, ValueError):
                    if i == 2:
                        raise
                    time.sleep(2)
    finally:
        for i in range(3):
            try:
                invoke("stop", "-s", name)
                break
            except subprocess.SubprocessError:
                if i == 2:
                    raise
                time.sleep(3)
        with (folder / "after.txt").open("w") as f:
            invoke("usage", stdout=f)
        print("inactive", "Active assignments: 0" in (folder / "after.txt").read_text())


if __name__ == "__main__":
    run()
