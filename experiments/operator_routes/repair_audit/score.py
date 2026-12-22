"""Per-example comparison of repaired cuts with the uncut network."""

import numpy as np
import torch

from experiments.universal_delta import bench, projection as proj

COLUMNS = ("correct", "agree", "layer_sse", "logit_sse", "kl", "count")
BATCH = 64


@torch.no_grad()
def features(net, layer, x):
    """Skip path (without the old bias, which proj.middle adds), mixing features and uncut layer output for one view."""
    skip, feats = zip(*(proj.prefix(net, layer, b) for b in x.split(BATCH)), strict=True)
    weight = torch.from_numpy(bench.matrix(bench.projection(net, layer)))
    full = [proj.middle(net, layer, s, f, weight) for s, f in zip(skip, feats, strict=True)]
    return torch.cat(skip), torch.cat(feats), torch.cat(full)


def kl(teacher, student):
    """KL(teacher || student) of the class distributions, one value per example."""
    p, q = teacher.log_softmax(1), student.log_softmax(1)
    return (p.exp() * (p - q)).sum(1)


@torch.no_grad()
def compare(net, layer, view, labels, keep, arms):
    """{arm: array (examples, COLUMNS without count)}; arms map to (weight, shift) or None for uncut."""
    rows = {a: [] for a in arms}
    for skip, feats, full, truth in zip(*(v.split(BATCH) for v in (*view, labels)), strict=True):
        gold = proj.suffix(net, layer, full)
        thin = feats[:, :, keep]
        for arm, repair in arms.items():
            z = full if repair is None else proj.middle(net, layer, skip, thin, repair[0])
            if repair is not None and repair[1] is not None:
                z = z + repair[1]
            out = proj.suffix(net, layer, z)
            columns = (
                out.argmax(1) == truth,
                out.argmax(1) == gold.argmax(1),
                (z - full).double().square().sum((1, 2)),
                proj.center(out - gold).double().square().sum(1),
                kl(gold.double(), out.double()),
            )
            rows[arm].append(torch.stack([c.double() for c in columns], 1))
    return {a: torch.cat(r).numpy() for a, r in rows.items()}


def total(rows, index=slice(None)):
    """Column sums and the number of examples."""
    part = rows[index]
    return [*part.sum(0).tolist(), len(part)]


def ratio(a, b):
    """Log ratio; a KL in float32 can round to just below zero and counts as zero."""
    return float(np.log((max(a, 0.0) + 1.0e-12) / (max(b, 0.0) + 1.0e-12)))
