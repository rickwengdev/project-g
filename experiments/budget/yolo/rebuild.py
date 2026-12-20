"""Reconstruct the locked export without any images or caches. Never overwrite a model."""

import argparse
import hashlib
import json

import numpy as np
import onnx
from onnx.numpy_helper import to_array

from experiments.direction.base import digest

from .common import ORIG, OUT, ROOT
from .reduce import MIXER, fuse, prune, tensors
from .select import fold

RECIPE = OUT / "coefficients.json"


def extract():
    # Save the 751x18 compensation map, not the updated 768x751 model weights.
    removed = json.loads((OUT / "structure.json").read_text())["removed"]
    active = np.delete(np.arange(769), removed)
    with np.load(ROOT / "moments.npz") as f:
        gram = f["gram"]
    gram[np.arange(768), np.arange(768)] += 1e-4 * np.diag(gram)[:768] + 1e-10
    coeff = np.linalg.solve(gram[active][:, active], gram[active][:, removed])
    return {"compensation": coeff.tolist(), "affine_delta": np.load(ROOT / "selected.npy").tolist()}


def validate(coefficients):
    structure = json.loads((OUT / "structure.json").read_text())
    chosen = json.loads((OUT / "selection.json").read_text())
    assert digest(ORIG) == structure["input_sha256"]
    reduced = fuse(onnx.load(ORIG))
    p = tensors(reduced)
    cols = np.column_stack(
        (to_array(p[MIXER + "weight"])[:, :, 0, 0], to_array(p[MIXER + "bias"]))
    ).astype("d")
    removed = structure["removed"]
    comp = np.asarray(coefficients["compensation"], dtype="d")
    fit = np.delete(cols, removed, axis=1) + cols[:, removed] @ comp.T
    prune(reduced, removed, fit)
    if hashlib.sha256(reduced.SerializeToString()).hexdigest() != structure["sha256"]:
        raise ValueError("Pruned model mismatch")
    selected = fold(np.asarray(coefficients["affine_delta"], dtype="f"), model=reduced)
    result = selected.SerializeToString()
    if hashlib.sha256(result).hexdigest() != chosen["sha256"]:
        raise ValueError("Selected model mismatch")
    return result


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument(
        "--record",
        action="store_true",
        help="Save training coefficients after verifying both model digests",
    )
    cli.add_argument("--restore", action="store_true", help="Write candidate.onnx only when missing")
    args = cli.parse_args()
    data = extract() if args.record else json.loads(RECIPE.read_text())
    blob = validate(data)
    if args.record:
        RECIPE.write_text(json.dumps(data, separators=(",", ":")) + "\n")
    if args.restore:
        ROOT.mkdir(parents=True, exist_ok=True)
        with (ROOT / "candidate.onnx").open("xb") as dest:
            dest.write(blob)
    print("Verified ONNX SHA-256", hashlib.sha256(blob).hexdigest())
