"""Train a small set operator on a disjoint WIDER training split.

Only the labelled training split is used for optimization. The validation and
external test APIs are kept in separate programs. Output is a pure NPZ model.
"""

from __future__ import annotations

import json
import sys
from time import perf_counter

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from experiments.single.dataset import labels

from ..common import HERE, OUT, ROOT, digest, save
from ..reserve.statistics import measure
from . import features, local, operator

WORK = ROOT / "explore/learn"
REPORT = OUT / "explore/learn"
ORIG = ("y7", "high", "wide", "tiny")
torch.set_num_threads(2)


class SetOperator(nn.Module):
    def __init__(self, width=48):
        super().__init__()
        self.enc1 = nn.Linear(len(features.OBS) + len(features.SCENE), width)
        self.enc2 = nn.Linear(width, width)
        self.field = nn.Linear(width, 9)
        self.pool1 = nn.Linear(width + len(features.SCENE) + 4, width)
        self.pool2 = nn.Linear(width, width // 2)
        self.out = nn.Linear(width // 2, 6)
        nn.init.zeros_(self.field.bias)
        nn.init.zeros_(self.out.bias)

    def forward(self, obs, glob, offset, weight, index):
        h = F.silu(self.enc1(torch.cat((obs, glob[index]), 1)))
        h = F.silu(self.enc2(h))
        fields = self.field(h)

        def add(a):
            return a.new_zeros((len(glob), a.shape[1])).index_add_(0, index, a)

        w = torch.exp(2.5 * torch.tanh(fields[:, :4])) * weight[:, None]
        move = offset + 0.1 * torch.tanh(fields[:, 4:8])
        delta = add(w * move) / add(w).clamp_min(1.0e-12)
        gate = torch.exp(2.0 * torch.tanh(fields[:, 8:9])) * weight[:, None]
        summary = add(h * gate) / add(gate).clamp_min(1.0e-12)
        dense = F.silu(self.pool1(torch.cat((summary, glob, delta * 6.0), 1)))
        output = self.out(F.silu(self.pool2(dense)))
        pred = delta + 0.06 * torch.tanh(output[:, :4])
        logits = torch.logit(glob[:, 1], eps=0.0001)[:, None] + output[:, 4:6]
        return pred, logits


def overlap(x, y, wh):
    # Relative centre and log width/height coordinates. Include WIDER's +1
    # in original pixel units, without changing the physical output boxes.
    side = x[:, 2:4].exp() * wh
    dims = y[:, 2:4].exp() * wh
    absdiff = abs(x[:, :2] - y[:, :2]) * wh
    span = (
        torch.minimum(
            torch.minimum(side, dims), (side + dims) * 0.5 - absdiff
        ).clamp_min(-1.0)
        + 1.0
    )
    inter = span.prod(1)
    return inter / ((side + 1.0).prod(1) + (dims + 1.0).prod(1) - inter).clamp_min(
        1.0e-6
    )


def loss(pair, target, sides, ranking_weight=1.0):
    pred, logit = pair
    valid = target[:, 4]
    use = target[:, 5] > 0.0
    iou = overlap(pred, target[:, :4], sides)
    w = target[:, 5].clamp_min(0.05).sqrt() * use
    smooth = F.smooth_l1_loss(pred, target[:, :4], beta=0.04, reduction="none").mean(1)
    loc = ((1 - iou + 1.2 * smooth) * w).sum() / w.sum().clamp_min(1.0)
    q = iou.detach()[:, None] - pred.new_tensor([0.5, 0.75])
    # Retain positive supervision for near-threshold correctable boxes.
    soft = ((q >= 0).float() * 0.68 + torch.sigmoid(q / 0.045) * 0.32) * use[:, None]
    bce = F.binary_cross_entropy_with_logits(logit, soft, reduction="none")
    # A pairwise logistic term between high-scoring false detections and
    # true detections in the same minibatch specifically targets precision.
    keep = valid.bool()
    p = logit[(soft[:, 0] > 0.8) & keep, 0]
    neg = logit[(soft[:, 0] < 0.2) & keep, 0]
    ordering = logit.sum() * 0.0
    if len(p) and len(neg):
        top = neg.topk(min(len(neg), max(4, len(p) // 10))).values
        # Deterministic hard examples. Cap the quadratic activation memory.
        p = p[:512]
        ordering = F.softplus(top[None, :] - p[:, None] + 0.25).mean()
    cls = (bce[:, 0] * valid).sum() / valid.sum().clamp_min(1.0)
    strict = (bce[:, 1] * valid).sum() / valid.sum().clamp_min(1.0)
    return (
        1.4 * loc + 2.5 * cls + 0.85 * strict + 0.06 * ranking_weight * ordering,
        torch.stack([loc, cls, strict, ordering]).detach(),
    )


def inputs(t):
    return tuple(torch.from_numpy(np.ascontiguousarray(v)) for v in t.arrays())


def parameters(net):
    return {k: v.detach().cpu().numpy() for k, v in net.state_dict().items()}


def save_weights(net, path):
    path.parent.mkdir(exist_ok=True, parents=True)
    with path.with_suffix(".tmp").open("wb") as f:
        np.savez(
            f, **parameters(net), obs=list(features.OBS), glob=list(features.SCENE)
        )
    path.with_suffix(".tmp").replace(path)


def stream(source, part, views=None, threshold=0.05):
    if part not in ("train", "check"):
        raise ValueError("Training programs cannot access evaluation images")
    if source == "four":
        yield from local.stream(part, views or ORIG)
    elif source == "cuda":
        from . import bank

        yield from bank.stream(part, views, threshold)
    else:
        raise ValueError("Unknown calibration bank")


def dataset(source, part, views=None, threshold=0.05):
    allgt = labels()
    result = []
    keys = []
    for k, (w, h), raw in stream(source, part, views, threshold):
        a = allgt[k]
        b = a[(a[:, 2:4] > 0).all(1)].astype("d")
        gt = (b[:, :4], b[:, 4] == 0)
        v = features.make(raw, w, h)
        y = features.targets(v, gt) if v is not None else None
        result.append((k, v, y, gt))
        keys.append(k)
    if not result or len(set(keys)) != len(keys):
        raise ValueError("Bad training split")
    return result


def evaluate(data, net):
    ref = {}
    out = {}
    model = parameters(net)
    for k, t, _, gt in data:
        ref[k] = gt
        out[k] = (
            operator.decode(t, operator.infer(t, model))
            if t is not None
            else np.empty((0, 5), "f")
        )
    return [float(measure(out, ref, cut=z)[0]) for z in (0.5, 0.75)]


def run(
    tag, source="four", views=None, threshold=0.05, epochs=26, seed=5331, ranking=1.0
):
    print("starting", tag, source, views, flush=True)
    if (REPORT / f"{tag}.json").exists():
        raise FileExistsError("Training receipt exists")
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    started = perf_counter()
    train = dataset(source, "train", views, threshold)
    check = dataset(source, "check", views, threshold)
    if {k for k, *_ in train} & {k for k, *_ in check}:
        raise ValueError("Monitor overlap")
    indices = np.array([i for i, (_, v, _, _) in enumerate(train) if v is not None])
    model = SetOperator()
    opt = torch.optim.AdamW(
        model.parameters(), lr=0.003, betas=(0.9, 0.98), weight_decay=0.005
    )
    rows = sum(len(train[i][1].base) for i in indices)
    obs = sum(len(train[i][1].obs) for i in indices)
    positive = sum(int((train[i][2][:, 5] >= 0.5).sum()) for i in indices)
    print(
        "prepared",
        len(indices),
        rows,
        obs,
        positive,
        round(perf_counter() - started, 1),
        flush=True,
    )
    trace = []
    for e in range(epochs):
        mark = perf_counter()
        model.train()
        log = []
        for i, ids in enumerate(
            np.array_split(rng.permutation(indices), max(1, len(indices) // 20))
        ):
            t, _ = features.combine([train[n][1] for n in ids])
            y = torch.from_numpy(np.concatenate([train[n][2] for n in ids]))
            rate = 0.0028 * (
                0.05
                + 0.95
                * 0.5
                * (1 + np.cos(np.pi * (e + i * 20 / len(indices)) / epochs))
            )
            opt.param_groups[0]["lr"] = float(rate)
            opt.zero_grad(set_to_none=True)
            out = model(*inputs(t))
            value, terms = loss(out, y, torch.from_numpy(t.base[:, 2:4]), ranking)
            value.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 2.0, error_if_nonfinite=True)
            opt.step()
            log.append(terms.tolist())
        record = {
            "epoch": e + 1,
            "loss": np.mean(log, 0).tolist(),
            "train_s": perf_counter() - mark,
        }
        if e + 1 in (1, 2, 4, 8, 14, 20, epochs):
            model.eval()
            record["monitor"] = evaluate(check, model)
        trace.append(record)
        print(json.dumps(record), flush=True)
    model.eval()
    dest = WORK / (tag + ".npz")
    save_weights(model, dest)
    inference = operator.read(dest)
    errors = np.zeros(2)
    with torch.no_grad():
        for _, t, _, _ in check:
            if t is None:
                continue
            ref = model(*inputs(t))
            y = operator.infer(t, inference)
            err = [abs(a.numpy() - b).max() for a, b in zip(ref, y, strict=True)]
            errors = np.maximum(errors, err)
    if errors[0] > 0.00005 or errors[1] > 0.001:
        raise ArithmeticError(("Deployment parity", errors))
    report = {
        "name": tag,
        "source": source,
        "views": list(views or ORIG),
        "threshold": threshold,
        "epochs": epochs,
        "ranking_weight": ranking,
        "seed": seed,
        "training_images": len(train),
        "fitted": len(indices),
        "training_candidates": rows,
        "observations": obs,
        "monitor_images": len(check),
        "foreground": positive,
        "parameters": sum(p.numel() for p in model.parameters()),
        "max_parity_error": errors.tolist(),
        "sha256": digest(dest),
        "seconds": perf_counter() - started,
        "trace": trace,
        "code": {
            f: digest(HERE / "explore" / f)
            for f in ["learn.py", "features.py", "operator.py", "pool.py"]
        },
        "scope": "Labelled WIDER training supervision. Final epoch only. No validation or independent labels used to fit. Separate from unsupervised adaptation.",
    }
    save(REPORT / f"{tag}.json", report)
    print("fitted", tag, report["parameters"], errors, flush=True)


if __name__ == "__main__":
    if len(sys.argv) == 2:
        run(sys.argv[1])
    else:
        run(
            sys.argv[1],
            sys.argv[2],
            sys.argv[3].split(","),
            float(sys.argv[4]),
            int(sys.argv[5]),
            int(sys.argv[6]),
            float(sys.argv[7]),
        )
