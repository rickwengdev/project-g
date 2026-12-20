"""Data and model downloads are content pinned. Annotations stay zipped until evaluation."""

import json
import subprocess

from .base import HERE, PLAN, ROOT, digest

MODELS = json.loads((HERE / "assets.json").read_text())


def fetch():
    ROOT.mkdir(mode=0o700, parents=True, exist_ok=True)
    info = PLAN["external"]
    pairs = {k + ".onnx": v for k, v in MODELS.items()}
    for file in ["images.zip", "annotations.zip"]:
        pairs[file] = (
            f"https://huggingface.co/datasets/{info['repo']}/resolve/{info['revision']}/{file}",
            info[file],
        )
    for name, (url, sha) in pairs.items():
        path = ROOT / name
        tmp = path if path.exists() else path.with_suffix(".partial")
        if tmp != path:
            subprocess.run(
                ["curl", "--max-time", "320", "--retry", "2", "-fsSL", url, "-o", str(tmp)], check=True
            )
        if digest(tmp) != sha:
            raise ValueError("Asset integrity: " + name)
        if path != tmp:
            tmp.replace(path)
        print(name, sha, flush=True)


if __name__ == "__main__":
    fetch()
