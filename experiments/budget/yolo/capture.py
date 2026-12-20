"""Cache sparse raw anchor cells on local fit/dev images for offline head fitting."""

import argparse
import pickle
from time import perf_counter

import numpy as np

from experiments.direction.base import digest

from .common import ORIG, PANELS, ROOT, detector, images, prepare

CUT = -6.0


def sparse(raw):
    # Capture every sibling in cell-major order once any anchor is above the floor.
    out = []
    for tensor in raw:
        z = tensor[0]
        y, x = np.nonzero(z[:, :, :, 4].max(axis=0) > CUT)
        out.append(
            (np.column_stack((x, y)).astype("i"), z.transpose(1, 2, 0, 3)[y, x].reshape(len(y), 18))
        )
    return out


def capture(path, parts, coreml):
    ROOT.mkdir(exist_ok=True, parents=True)
    model = detector(path, coreml)
    start = perf_counter()
    print(path, model.net.net.get_providers(), flush=True)
    for part in parts:
        for domain in PANELS:
            rows = {}
            for i, (key, img) in enumerate(images(domain, part)):
                blob, scale = prepare(img)
                raw = model.net.run(blob)
                if not all(np.isfinite(x).all() for x in raw):
                    raise ValueError("Non-finite network outputs")
                rows[key] = (scale, sparse(raw))
                if i % 256 == 0:
                    print(domain, part, i, round(perf_counter() - start, 1), flush=True)
            with (ROOT / f"{path.stem}_{domain}_{part}.pkl").open("wb") as f:
                pickle.dump((digest(path), CUT, rows), f, protocol=5)
            print(domain, part, len(rows), round(perf_counter() - start, 1), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", choices=("yolo5m", "pruned", "candidate"), default="pruned")
    parser.add_argument("--parts", choices=("fit", "dev"), nargs="+", default=["fit", "dev"])
    parser.add_argument("--cpu", action="store_true")
    args = parser.parse_args()
    capture(ORIG if args.model == "yolo5m" else ROOT / (args.model + ".onnx"), args.parts, not args.cpu)
