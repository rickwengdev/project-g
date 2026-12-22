"""Independent check of the repair audit's central claim.

1. Recompute the accuracy contrasts from the per-cut files with separate code.
2. Fit ordinary least squares with and without an intercept from scratch on
   every seed-137 network and compare, cut by cut, with the audit's D3 and D4.
Written without reading the audit's fitting code (fits.py).
"""

import json
from pathlib import Path

import numpy as np
import torch

from experiments.universal_delta import bench, unseen
from experiments.universal_delta import projection as proj

ROOT = Path(__file__).resolve().parents[3]
CELLS = ROOT / "data/operator_routes/repair_audit/confirm"
NETS = ROOT / "data/operator_routes/repair_audit/nets"
OUT = ROOT / "reports/operator_routes/referee"
SEEDS = (137, 281, 523)


def task_table(arms):
    """accuracy[task, arm]: mean over networks, seeds and layers of the clean-view accuracy."""
    rows = []
    for task in unseen.NAMES:
        cuts = []
        for kind in bench.NETWORKS:
            for seed in SEEDS:
                doc = json.loads((CELLS / f"{task}_{kind}_{seed}.json").read_text())
                col = doc["columns"]
                for layer in bench.LAYERS:
                    clean = doc["layers"][layer]["views"]["clean"]
                    cuts.append([100 * clean[a][col.index("correct")] / clean[a][col.index("count")] for a in arms])
        rows.append(np.mean(cuts, 0))
    return np.array(rows)


def contrasts():
    arms = ["D0", "D1", "D3", "D4", "D6", "D7", "D8", "D9", "D10", "E2"]
    acc = task_table(arms)
    rng = np.random.default_rng(987654321)
    ucr = np.array([t in unseen.UCR for t in unseen.NAMES])
    groups = [np.flatnonzero(ucr), np.flatnonzero(~ucr)]
    draws = np.stack([np.concatenate([rng.choice(g, len(g)) for g in groups]) for _ in range(10000)])
    out = {"macro": dict(zip(arms, acc.mean(0).round(4).tolist()))}
    for a, b in (("D7", "D3"), ("D4", "D3"), ("D7", "D4"), ("D6", "D4"), ("D8", "D4"), ("D9", "D4"), ("D10", "D4"), ("E2", "D4"), ("D0", "D4")):
        d = acc[:, arms.index(a)] - acc[:, arms.index(b)]
        low, high = np.quantile(d[draws].mean(1), [0.025, 0.975])
        out[f"{a}-{b}"] = [round(float(d.mean()), 4), round(float(low), 4), round(float(high), 4), int((d > 1e-9).sum()), int((d < -1e-9).sum())]
    return out


def refit(task, kind, seed=137):
    """My own D3 and D4 for both layers of one network; returns correct counts on the clean test view."""
    with np.load(unseen.ROOT / f"{task}.npz", allow_pickle=False) as z:
        x, y, xt, yt = (torch.from_numpy(z[c]) for c in ("x", "y", "xt", "yt"))
    net = bench.Backbone(x.shape[1:-1], x.shape[-1], int(y.max() + 1), kind, dim=24)
    net.load_state_dict(torch.load(NETS / f"{task}_{kind}_{seed}.pt", weights_only=True))
    net = net.eval().requires_grad_(False)
    chosen = torch.randperm(len(x), generator=torch.Generator().manual_seed(seed + 313))[:128]
    views = bench.scenarios(x[chosen], seed + 381)
    out = {}
    with torch.no_grad():
        for layer in bench.LAYERS:
            w = bench.matrix(bench.projection(net, layer)).astype("d")
            feats = [proj.prefix(net, layer, v)[1].double().numpy() for v in views]
            keep = bench.compress.choose(
                feats[0].reshape(-1, len(w)), w, 12 if layer == "ff" else 8,
                8 if layer == "mixer" and net.kind == "attention" else 1,
            )
            gone = np.setdiff1d(np.arange(len(w)), keep)
            design = np.concatenate([f[:, :, keep].reshape(-1, len(keep)) for f in feats])
            lost = np.concatenate([(f[:, :, gone] @ w[gone]).reshape(-1, w.shape[1]) for f in feats])
            plain = np.linalg.lstsq(design, lost, rcond=1e-8)[0]
            both = np.linalg.lstsq(np.column_stack([design, np.ones(len(design))]), lost, rcond=1e-8)[0]
            arms = {
                "D3": (torch.from_numpy((w[keep] + plain).astype("f")), None),
                "D4": (torch.from_numpy((w[keep] + both[:-1]).astype("f")), torch.from_numpy(both[-1].astype("f"))),
            }
            hits = dict.fromkeys(arms, 0)
            for i, part in enumerate(xt.split(64)):
                skip, values = proj.prefix(net, layer, part)
                truth = yt[i * 64 : i * 64 + len(part)]
                for name, (weight, shift) in arms.items():
                    mid = proj.middle(net, layer, skip, values[:, :, keep], weight)
                    if shift is not None:
                        mid = mid + shift
                    hits[name] += int((proj.suffix(net, layer, mid).argmax(1) == truth).sum())
            out[layer] = {"keep": keep.tolist(), **hits}
    return out


def main():
    torch.set_num_threads(2)
    report = {"contrasts_recomputed": contrasts(), "refit": {"cuts": 0, "same_keep": 0, "D3_exact": 0, "D4_exact": 0, "D3_max_gap": 0, "D4_max_gap": 0}}
    mine = {"D3": [], "D4": []}
    theirs = {"D3": [], "D4": []}
    tally = report["refit"]
    for task in unseen.NAMES:
        for kind in bench.NETWORKS:
            got = refit(task, kind)
            doc = json.loads((CELLS / f"{task}_{kind}_137.json").read_text())
            col = doc["columns"]
            for layer in bench.LAYERS:
                clean = doc["layers"][layer]["views"]["clean"]
                tally["cuts"] += 1
                tally["same_keep"] += got[layer]["keep"] == doc["layers"][layer]["keep"]
                for arm in ("D3", "D4"):
                    a, b = got[layer][arm], clean[arm][col.index("correct")]
                    n = clean[arm][col.index("count")]
                    tally[f"{arm}_exact"] += a == b
                    tally[f"{arm}_max_gap"] = max(tally[f"{arm}_max_gap"], abs(a - b))
                    mine[arm].append(100 * a / n)
                    theirs[arm].append(100 * b / n)
    tally["mean_accuracy_mine"] = {k: round(float(np.mean(v)), 4) for k, v in mine.items()}
    tally["mean_accuracy_audit"] = {k: round(float(np.mean(v)), 4) for k, v in theirs.items()}
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "repair_intercept.json").write_text(json.dumps(report, indent=1) + "\n")
    print(json.dumps(report, indent=1))


if __name__ == "__main__":
    main()
