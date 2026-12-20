"""Run the original and selected ONNX models directly on the same development images."""

import argparse
import json
from time import perf_counter
from zipfile import ZipFile

import numpy as np

from dataset import decode

from .capture import members
from .detector import OUT, ROOT, Detector, budget, checked, heads, source
from .fit import DOMAINS, metrics, read


def audit(name):
    stock = checked(source(name))
    folded = checked(ROOT / "candidate.onnx")
    a, b = stock.graph, folded.graph
    if a.node != b.node or a.input != b.input or a.output != b.output:
        raise ValueError("Topology drift")
    changed = []
    for x, y in zip(a.initializer, b.initializer, strict=True):
        if x.name != y.name or x.dims != y.dims or x.data_type != y.data_type:
            raise ValueError("Parameter layout drift")
        if x != y:
            changed.append(x.name)
    allowed = set(heads(name))
    allowed.update(x.removesuffix(".bias") + ".weight" for x in heads(name))
    if not set(changed) <= allowed:
        raise ValueError("Unexpected parameter changes")
    return {"changed": changed, "budget": budget(ROOT / "candidate.onnx")}


def run(coreml):
    freeze = json.loads((OUT / "frozen.json").read_text())
    name = freeze["selection"].split("_")[0]
    result = {"graph": audit(name), "coreml": coreml}
    n = json.loads((OUT / f"{name}.json").read_text())["n_max"]
    for key in [name, "candidate"]:
        model = Detector(coreml=coreml, model=key)
        result[key] = {}
        for domain in DOMAINS:
            src, files = members(domain, "dev", n)
            _, gt = read(name, domain, "dev")
            predictions = {}
            times = []
            with ZipFile(src) as archive:
                for i, (k, member) in enumerate(files.items()):
                    img = decode(archive.read(member))
                    t = perf_counter()
                    pred = model(img)[:, [0, 1, 2, 3, 14]]
                    if i >= 8:
                        times.append((perf_counter() - t) * 1000)
                    predictions[k] = pred
            row = metrics(predictions, gt)
            row.update(
                n=len(files), median_ms=float(np.median(times)), p95_ms=float(np.percentile(times, 95))
            )
            result[key][domain] = row
            np.savez(ROOT / f"direct_{key}_{domain}.npz", **predictions)
            print(key, domain, row, flush=True)
    (OUT / "verified.json").write_text(json.dumps(result, indent=2) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--coreml", action="store_true")
    run(parser.parse_args().coreml)
