"""Image-wise outcomes and independent physical replay assertions."""

from __future__ import annotations

import hashlib

import numpy as np
import torch
from torch.nn import functional as F

if __package__:
    from . import repair, surgery
else:
    import repair
    import surgery

METRICS = ("top1", "top5", "agreement", "logit_sse", "layer_sse", "nll")


def fingerprint(tensor):
    return hashlib.sha256(
        tensor.detach().cpu().contiguous().numpy().tobytes()
    ).hexdigest()


@torch.no_grad()
def verify(m, key, ids, params, images):
    w = surgery.weight(m, key)
    h, skip = surgery.prefix(m, key, images)
    tail = surgery.Tail(m, key).eval()
    record = {}
    for arm in repair.ARMS:
        original = arm == "original"
        a = m if original else surgery.narrow(m, key, ids, params[arm])
        layer = w if original else params[arm]
        y, counts = surgery.profile(a, images)
        predicted = tail((h if original else h[:, :, ids]) @ layer, skip)
        torch.testing.assert_close(predicted, y, atol=5.0e-4, rtol=2.0e-4)
        delta = float(abs(y - predicted).max())
        record[arm] = {
            **counts,
            "weight": fingerprint(layer),
            "error": delta,
            "probes": len(y),
        }
        del a
    for metric in ("mac", "parameters"):
        n = record["naive"][metric]
        if n >= record["original"][metric] or not all(
            record[a][metric] == n for a in params
        ):
            raise ArithmeticError("Not physically narrowed at fixed cost")
    return record


@torch.no_grad()
def score(m, key, ids, params, x, y, *, batch=48):
    w = surgery.weight(m, key)
    tail = surgery.Tail(m, key).eval()
    rows = []
    for i, a in enumerate(x.split(batch)):
        a = repair.normalize(a.to(w.device))
        truth = y[i * batch : i * batch + len(a)].to(w.device)
        h, skip = surgery.prefix(m, key, a)
        projection = h @ w
        source = tail(projection, skip)
        lead = source.argmax(1)
        slim = h[:, :, ids]
        metrics = []
        for arm in repair.ARMS:
            z = projection if arm == "original" else slim @ params[arm]
            logits = source if arm == "original" else tail(z, skip)
            labels = logits.argmax(1)
            columns = [
                labels == truth,
                (logits.topk(5, 1).indices == truth[:, None]).any(1),
                labels == lead,
                repair.center(logits - source).square().sum(1),
                (z - projection).square().flatten(1).sum(1),
                F.cross_entropy(logits, truth, reduction="none"),
            ]
            metrics.append(torch.stack(columns, 1))
        rows.append(torch.stack(metrics, 1).cpu())
    values = torch.cat(rows).numpy()
    if not np.isfinite(values).all() or values.shape != (
        len(y),
        len(repair.ARMS),
        len(METRICS),
    ):
        raise ArithmeticError("Invalid score")
    return values
