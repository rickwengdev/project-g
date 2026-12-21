"""Deploy a fixed 640 coordinate recipe with the matching box decoder."""

from __future__ import annotations

import argparse
import hashlib
import json
from functools import lru_cache
from pathlib import Path
from zipfile import ZipFile

import numpy as np

if __package__:
    from experiments.frontier.runtime import Session
    from experiments.l4.common import finish
    from experiments.selective import models
    from experiments.selective.frontier import six
    from experiments.selective.public import pg_models as pg

    from ...common import BASE, DATA
    from .. import patch
    from . import layout
else:
    import layout
    import patch
    import pg_local as pg


def sha(blob):
    return hashlib.sha256(blob).hexdigest()


@lru_cache(maxsize=1)
def records():
    if __package__:
        path = BASE / "output/universal_delta/coordinate-delta.zip"
        with ZipFile(path) as f:
            blob = f.read("coordinates.json")
    else:
        blob = Path(__file__).with_name("coordinates.json").read_bytes()
    if sha(blob) != PIN:
        raise ValueError("Unexpected coordinate catalog")
    return json.loads(blob)["models"]


def compile_bytes(raw, key):
    entry = records()[key]
    if sha(raw) != entry["source"]:
        raise ValueError("Source must match the pinned original release")
    result = layout.build(raw, entry["recipe"])
    if sha(result) != entry["output"]:
        raise ArithmeticError("Unverified rebuilt model")
    return result


def inputs(key, bgr):
    """Letterbox and normalize exactly once. Padding precedes correction."""
    canvas, scale = pg.center(bgr)
    entry = records()[key]
    x = pg.blob(canvas, entry["mode"], scale)
    return x, layout.geometry(scale, entry["recipe"])


def boxes(key, network_outputs, geometry):
    """Return pre-NMS candidates in original image pixels."""
    entry = records()[key]
    return pg.decode(layout.decoder(entry, entry["recipe"]), network_outputs, geometry)


def resolve(key):
    if key not in records() or key not in models.FILES:
        raise ValueError("這個版本只涵蓋原始的 26 個模型。")
    info = records()[key]
    source = models.FILES[key]
    if not source.is_file() or pg.digest(source) != info["source"]:
        raise ValueError("缺少雜湊吻合的原始模型。")
    if info["output"] == info["source"]:
        return source
    dest = DATA / "face/coordinate/deployed" / (key + ".onnx")
    if not dest.exists():
        try:
            patch.write(compile_bytes(source.read_bytes(), key), dest)
        except FileExistsError:
            pass
    if pg.digest(dest) != info["output"]:
        raise ValueError("座標版快取不符合驗收版本。")
    return dest


def session(key, file, coreml):
    if key in six.KEYS:
        return six.session(key, coreml, path=file)
    return Session(key, 640, coreml, file=file)


def detector(key, coreml=False):
    net = session(key, resolve(key), coreml)

    def run(image):
        blob, info = inputs(key, image)
        pred = boxes(key, net.run(blob), info)
        tagged = np.column_stack((pred, np.zeros(len(pred), "f")))
        return finish(tagged)[:, :5]

    return run


def main():
    parser = argparse.ArgumentParser(
        description="Build or verify a 640x640 ONNX coordinate recipe, retaining the supplied decoder."
    )
    parser.add_argument("action", choices=("list", "apply", "verify"))
    parser.add_argument("source", type=Path, nargs="?")
    parser.add_argument("output", type=Path, nargs="?")
    args = parser.parse_args()
    if args.action == "list":
        for k, e in sorted(records().items()):
            print(k, e["source"], e["recipe"]["strategy"])
        return
    if not args.source or not args.output:
        parser.error("Need input and output paths")
    raw = args.source.read_bytes()
    lookup = {e["source"]: k for k, e in records().items()}
    if sha(raw) not in lookup:
        raise ValueError("Unknown release")
    key = lookup[sha(raw)]
    changed = compile_bytes(raw, key)
    if args.action == "apply":
        patch.write(changed, args.output)
    elif args.output.read_bytes() != changed:
        raise ValueError("Wrong deployment graph")
    print(
        json.dumps(
            {
                "model": key,
                "size": 640,
                "sha256": sha(changed),
                "decoder_required": True,
                "graph_changed": raw != changed,
            }
        )
    )


PIN = "f60179e85147ba06843550da3e793a938328eaa520a0cda8478220c9cea75546"

if __name__ == "__main__":
    main()
