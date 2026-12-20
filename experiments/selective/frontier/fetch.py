"""Recover public ONNX releases only, never execute uploaded code or deserialize PyTorch pickles."""

import argparse
import json
import subprocess
from pathlib import Path
from tempfile import TemporaryDirectory
from urllib.parse import urlparse

from .audit import DATA, HERE, digest, graph

SPEC = json.loads((HERE / "assets.json").read_text())
MAIN = ("m6s", "m6n", "ys05", "ys25", "ys10", "yv2")


def fetch(key):
    spec = SPEC[key]
    url = spec["url"]
    parts = urlparse(url)
    if not (
        parts.scheme == "https"
        and parts.hostname in {"github.com", "huggingface.co"}
        and parts.path.endswith(".onnx")
    ):
        raise ValueError("Unexpected source")
    DATA.mkdir(exist_ok=True, parents=True)
    target = DATA / (key + ".onnx")

    def check(p):
        if p.stat().st_size != spec["bytes"] or digest(p) != spec["sha256"]:
            raise ValueError("Mismatch, refusing to use " + key)

    if not target.is_file():
        with TemporaryDirectory(dir=DATA) as folder:
            temp = Path(folder) / "model.onnx"
            subprocess.run(
                [
                    "curl",
                    "--proto",
                    "=https",
                    "--proto-redir",
                    "=https",
                    "-fLsS",
                    "--max-time",
                    "380",
                    "--retry",
                    "2",
                    "--max-filesize",
                    str(spec["bytes"]),
                    url,
                    "-o",
                    temp,
                ],
                check=True,
            )
            check(temp)
            graph(temp)
            target.hardlink_to(temp)
    check(target)
    model = graph(target)
    record = target.with_suffix(".json")

    def layout(nodes):
        return {
            n.name: [d.dim_value or d.dim_param for d in n.type.tensor_type.shape.dim]
            for n in nodes
        }

    if not record.is_file():
        cfg = dict(
            spec,
            alias=key,
            inputs=layout(model.graph.input),
            outputs=layout(model.graph.output),
            nodes=len(model.graph.node),
            metadata={m.key: m.value[:150] for m in model.metadata_props},
        )
        record.write_text(json.dumps(cfg, indent=2) + "\n")
    print(key, spec["sha256"])
    return target


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--all",
        action="store_true",
        help="Restore all inspected models, including excluded versions.",
    )
    parser.add_argument("--keys", nargs="+", choices=sorted(SPEC))
    args = parser.parse_args()
    for key in args.keys or (sorted(SPEC) if args.all else MAIN):
        fetch(key)
