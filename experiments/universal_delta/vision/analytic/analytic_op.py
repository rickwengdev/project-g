"""Weight-only, same-shape readout compensation for four nonlinear operator families."""

from __future__ import annotations

from copy import deepcopy

import numpy as np
import torch
from torch import nn

if __package__:
    from ... import prior
    from ..internal import surgery
else:
    import prior
    import surgery

ARMS = (
    "original",
    "naive",
    "analytic",
    "linear",
    "spatial",
    "diag",
    "mean_diag",
    "ols",
    "ridge",
    "ridge10",
    "blend",
    "energy_naive",
    "energy_ols",
    "energy_ridge",
    "energy_analytic",
    "obs_ols",
    "obs_ridge",
)
PURE = ("naive", "analytic", "linear", "spatial", "diag", "mean_diag")


def family(key):
    for kind in ("mobilenet_v3", "efficientnet", "resnet", "convnext"):
        if key.startswith(kind):
            return kind
    raise ValueError(key)


def exemplar(kind):
    return {
        "mobilenet_v3": "mobilenet_v3_large",
        "efficientnet": "mobilenet_v3_large",
        "resnet": "resnet50",
        "convnext": "convnext_tiny",
    }[kind]


def matrix(m, kind):
    if kind == "efficientnet":
        return m.classifier[-1].weight.detach().T.contiguous()
    return surgery.weight(m, exemplar(kind))


def parts(m, kind):
    def array(z):
        return z.detach().cpu().double().numpy()

    if kind == "convnext":
        layer = m.features[-1][-1].block
        norm = layer[2]
        expand = layer[3]
        W = array(expand.weight)
        b = array(expand.bias) + W @ array(norm.bias)
        A = W * array(norm.weight)
        A -= A.mean(1, keepdims=True)
        scale = np.linalg.norm(A, axis=1)
        return A, b, scale, "gelu", 1.0
    if kind == "resnet":
        tail = m.layer4[-1]
        conv, bn = tail.conv2, tail.bn2
        activation, pool = "relu", 1.0
    else:
        conv, bn = m.features[-1][0], m.features[-1][1]
        activation = "silu" if kind == "efficientnet" else "hardswish"
        pool = 49.0
    return (
        array(conv.weight.flatten(1)),
        array(bn.bias),
        array(bn.weight),
        activation,
        pool,
    )


def weight_only(m, key):
    kind = family(key)
    filt, mean, scale, act, pool = parts(m, kind)
    W = matrix(m, kind).cpu().double().numpy()
    keep = prior.select((scale**2) * np.sum(W * W, axis=1), len(W) // 2)
    # Within this routine all responses are analytically inferred. No
    # calibration tensors are passed or captured.
    full = prior.moment(filt, mean, scale, act, pooling=pool)
    first = prior.moment(filt, mean, scale, act, pooling=pool, order=1)
    if pool != 1:
        spatial = prior.moment(filt, mean, scale, act, pooling=1.0)
    else:
        spatial = full
    v = prior.coefficients(mean, scale, act, order=0).flatten()
    rank1 = np.outer(v, v)
    rank1.flat[:: len(W) + 1] = np.diag(full)

    def project(h):
        return keep, prior.projection(h, W, keep).astype("f")

    results = {
        "naive": (keep, W[keep].astype("f")),
        "analytic": project(full),
        "linear": project(first),
        "spatial": project(spatial),
        "diag": project(np.diag(np.diag(full))),
        "mean_diag": project(rank1),
    }
    return results, full


def baseline(m, key, feature, moment, mask, *, clean):
    W = matrix(m, family(key)).cpu().double().numpy()
    pure, analytic = moment
    energy = prior.select(np.diag(clean) * np.sum(W * W, axis=1), len(W) // 2)
    regular = mask
    prior_blend = prior.trace_matched(feature, analytic, 0.5)
    # Recompute the weights when combining analytic and observed information.
    # Use block removal to keep the conditional baseline tractable at width 3072.
    obs = prior.eliminate(feature, W, len(W) // 2, ridge=0.01, block=64)

    def fit(ids, reg=0.001, G=feature):
        return ids, prior.projection(G, W, ids, ridge=reg).astype("f")

    return {
        **pure,
        "ols": fit(regular, 1.0e-10),
        "ridge": fit(regular),
        "ridge10": fit(regular, 0.1),
        "blend": fit(regular, G=prior_blend),
        "energy_naive": (energy, W[energy].astype("f")),
        "energy_ols": fit(energy, 1.0e-10),
        "energy_ridge": fit(energy),
        "energy_analytic": fit(energy, G=analytic),
        "obs_ols": fit(obs, 1.0e-10),
        "obs_ridge": fit(obs),
    }


def prefix(m, kind, x):
    return surgery.prefix(m, exemplar(kind), x)


class EfficientTail(nn.Module):
    def __init__(self, m):
        super().__init__()
        self.register_buffer("bias", m.classifier[-1].bias.detach())

    def forward(self, projection, skip):
        return projection[:, 0] + self.bias


def tail(m, kind):
    if kind == "efficientnet":
        return EfficientTail(m).eval()
    return surgery.Tail(m, exemplar(kind)).eval()


def narrow(m, kind, indices, weights):
    if kind != "efficientnet":
        return surgery.narrow(m, exemplar(kind), indices, weights)
    v = deepcopy(m).eval().requires_grad_(False)
    surgery._take(v.features[-1][0], indices)
    surgery._take(v.features[-1][1], indices)
    v.classifier[-1].in_features = len(indices)
    v.classifier[-1].weight = nn.Parameter(weights.T.contiguous(), requires_grad=False)
    return v


def tensors(mapping, device):
    return {
        k: (
            torch.as_tensor(i, device=device, dtype=torch.long),
            torch.as_tensor(w, device=device, dtype=torch.float32),
        )
        for k, (i, w) in mapping.items()
    }


@torch.no_grad()
def verify(model, key, params, images):
    kind = family(key)
    end = tail(model, kind)
    hidden, skip = prefix(model, kind, images)
    counts = {}
    for name in ("original", *params):
        if name == "original":
            new = model
            z = hidden
            w = matrix(model, kind)
        else:
            index, w = params[name]
            z = hidden[:, :, index]
            new = narrow(model, kind, index, w)
        direct, info = surgery.profile(new, images)
        gap = end(z @ w, skip) - direct
        torch.testing.assert_close(gap, torch.zeros_like(gap), atol=0.0008, rtol=0.0)
        counts[name] = {**info, "max_error": float(gap.abs().max())}
        del new
    for field in ("parameters", "mac"):
        if not all(
            counts[name][field] == counts["analytic"][field] < counts["original"][field]
            for name in params
        ):
            raise ValueError("Mismatch between structural controls")
    return counts


def compress(model, key):
    """One API for the tested FP32 torchvision releases, never loads a dataset."""
    if key not in (
        "resnet50",
        "resnet101",
        "convnext_tiny",
        "convnext_small",
        "efficientnet_b0",
        "efficientnet_b1",
        "mobilenet_v3_large",
        "mobilenet_v3_small",
    ):
        raise ValueError("Unverified architecture")
    if model.training or next(model.parameters()).dtype != torch.float32:
        raise ValueError("Expected an FP32 model in evaluation mode")
    result, _ = weight_only(model, key)
    indices, w = result["analytic"]
    params = tensors({"analytic": (indices, w)}, next(model.parameters()).device)[
        "analytic"
    ]
    out = narrow(model, family(key), *params)
    return out, {
        "kept": indices.tolist(),
        "before": sum(p.numel() for p in model.parameters()),
        "after": sum(p.numel() for p in out.parameters()),
    }
