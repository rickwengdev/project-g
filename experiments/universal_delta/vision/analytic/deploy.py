"""Build and reload a smaller FP32 image classifier offline from a pinned checkpoint."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import torch
from torchvision import models

if __package__:
    from ... import semantic
    from ...common import read
    from . import analytic_op as op
    from . import controls

    CHECKPOINTS = {
        k: v[2]
        for k, v in read(Path(__file__).with_name("sources.json"))["weights"].items()
    }
else:
    import analytic_op as op
    import controls
    import semantic

    CHECKPOINTS = json.loads(Path(__file__).with_name("checkpoints.json").read_text())

CHOICES = (
    "naive",
    "analytic",
    "linear",
    "quadratic",
    "udfc",
    "udfc_ridge",
    "mean",
    "joint",
    "uncertain",
    "directed",
    "half",
    "naive_half",
    "quadratic_half",
)
FORMAT = "projectg.pruned.v1"


def candidates(model, key):
    kind = op.family(key)
    parts = op.parts(model, kind)
    F, mu, scale, activation, pool = parts
    W = op.matrix(model, kind).cpu().double().numpy()
    extras = {}
    if kind != "convnext":
        bn = model.layer4[-1].bn2 if kind == "resnet" else model.features[-1][1]
        extras = {
            "mean_in": bn.running_mean.cpu().double().numpy(),
            "var_in": bn.running_var.cpu().double().numpy(),
            "epsilon": bn.eps,
        }
    matrices, _ = controls.fit(F, mu, scale, activation, pool, W, **extras)
    matrices.update(semantic.augment(model, kind, parts, W, matrices))
    ix = matrices["analytic"][0]
    matrices["naive"] = ix, W[ix].astype("f")
    return matrices


def shrink(model, key, method="analytic"):
    if (
        not isinstance(model, torch.nn.Module)
        or key not in CHECKPOINTS
        or method not in CHOICES
    ):
        raise ValueError("Unsupported model or correction")
    if model.training or next(model.parameters()).dtype != torch.float32:
        raise ValueError("Use an evaluation-mode FP32 model")
    if method == "analytic":
        return op.compress(model, key)
    changed = candidates(model, key)
    indices, weight = op.tensors(
        {method: changed[method]}, next(model.parameters()).device
    )[method]
    small = op.narrow(model, op.family(key), indices, weight)
    return small, {
        "kept": indices.cpu().tolist(),
        "before": sum(q.numel() for q in model.parameters()),
        "after": sum(q.numel() for q in small.parameters()),
    }


def load(file):
    item = torch.load(file, map_location="cpu", weights_only=True)
    k = item["model"]
    if (
        item["format"] != FORMAT
        or item["method"] not in CHOICES
        or k not in CHECKPOINTS
    ):
        raise ValueError("Not a compatible checkpoint")
    if CHECKPOINTS[k] != item["source"]:
        raise ValueError("Wrong source specification")
    q = models.get_model(k, weights=None).eval().requires_grad_(False)
    kind = op.family(k)
    shape = op.matrix(q, kind).shape
    ids = torch.as_tensor(item["kept"], dtype=torch.long)
    if (
        ids.shape != (shape[0] // 2,)
        or int(ids[0]) < 0
        or int(ids[-1]) >= shape[0]
        or not (ids[1:] > ids[:-1]).all()
    ):
        raise ValueError("Invalid width or channel order")
    net = op.narrow(q, kind, ids, torch.zeros(len(ids), shape[1]))
    net.load_state_dict(item["weights"], strict=True)
    return net.eval()


def build(source, output, method):
    src = Path(source)
    dest = Path(output)
    if dest.exists() or dest.is_symlink():
        raise FileExistsError("Refuse to overwrite an existing file")
    with src.open("rb") as f:
        h = hashlib.file_digest(f, "sha256").hexdigest()
    matching = [k for k, d in CHECKPOINTS.items() if d == h]
    if len(matching) != 1:
        raise ValueError(
            "Unrecognized checkpoint; only the pinned original releases are supported"
        )
    k = matching[0]
    model = models.get_model(k, weights=None).eval().requires_grad_(False)
    model.load_state_dict(
        torch.load(src, map_location="cpu", weights_only=True), strict=True
    )
    small, report = shrink(model, k, method)
    dest.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=dest.parent) as d:
        temp = Path(d) / "compressed.pth"
        torch.save(
            {
                "format": FORMAT,
                "weights": small.state_dict(),
                "source": h,
                "model": k,
                "method": method,
                "kept": report["kept"],
            },
            temp,
        )
        restored = load(temp)
        for name, v in small.state_dict().items():
            torch.testing.assert_close(
                restored.state_dict()[name], v, rtol=0.0, atol=0.0
            )
        dest.hardlink_to(temp)
    return {
        "key": k,
        "method": method,
        "parameters_before": report["before"],
        "parameters_after": report["after"],
    }


def main():
    p = argparse.ArgumentParser()
    p.add_argument("action", choices=["list", "compress"])
    p.add_argument("source", type=Path, nargs="?")
    p.add_argument("output", type=Path, nargs="?")
    p.add_argument("--method", choices=CHOICES, default="analytic")
    args = p.parse_args()
    if args.action == "list":
        for k, h in CHECKPOINTS.items():
            print(k, h)
        return
    if args.source is None or args.output is None:
        p.error("Need both an original and a new output filename")
    torch.set_num_threads(2)
    print(json.dumps(build(args.source, args.output, args.method)))


if __name__ == "__main__":
    main()
