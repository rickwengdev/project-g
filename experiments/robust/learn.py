"""Train an ordinal local residual under hard-negative and domain controls."""

import json
from itertools import product

import numpy as np
from scipy.optimize import minimize
from scipy.special import expit, logit

from experiments.frontier.wider_ap import flags
from experiments.single.head import decode, layout, load_graph
from experiments.single.learn import matches

from .data import OUT, ROOT, truth
from .head import KEY, ZERO, geometry, motion

DOMAINS = ("wider", "ufdd")


def frames(domain, part):
    labels = truth(domain, part)
    seen = []
    _, scales = layout(load_graph(KEY))
    op = motion()
    for f in sorted((ROOT / domain / part).glob("*.npz")):
        with np.load(f) as cache:
            roi, offset, idx, raw, hidden = [
                cache[k] for k in ("roi", "offsets", "idx", "raw", "features")
            ]
            for j, name in enumerate(cache["keys"]):
                seen.append(name)
                sl = slice(offset[j], offset[j + 1])
                ids = idx[sl].astype(int)
                moved = geometry(raw[sl], ids, scales, op)
                yield raw[sl], moved, ids, roi[j], hidden[sl], labels[name]
    if list(labels) != seen:
        raise ValueError("Incomplete training cache")


def samples(domain):
    parts = []
    for _, moved, ids, roi, features, (gt, valid) in frames(domain, "fit"):
        pred, anchor = decode(moved, ids, roi, True)
        if not len(pred):
            continue
        if len(gt):
            keep, hit = flags(pred, gt, valid[:, None])
            iou, matched = matches(pred[:, :4], gt)
            height = matched[:, 3]
            use, positive = keep[:, 0], hit[:, 0]
        else:
            use = np.ones(len(pred), bool)
            positive = np.zeros(len(pred), bool)
            iou = np.zeros(len(pred))
            height = np.zeros(len(pred))
        # Include every match and the highest-scoring unmatched detections per frame.
        top = np.flatnonzero(use & ~positive)[:40]
        take = np.union1d(top, np.flatnonzero(positive))
        quality = positive[take] * iou[take]
        parts.append(
            np.column_stack(
                [
                    features[anchor[take] // 2],
                    logit(pred[take, 4].clip(1e-12, 1 - 1e-7)),
                    anchor[take] % 2,
                    quality,
                    positive[take],
                    np.full(len(take), not len(gt)),
                    height[take],
                ]
            ).astype("f")
        )
    return np.vstack(parts)


def center(d, columns):
    # Regress out each anchor's calibrated logit and offset. Thus a correction
    # cannot be learned solely by shifting thresholds or rescaling scores.
    x = d[:, :columns].astype("d")
    z = d[:, 512].astype("d")
    a = d[:, 513].astype(int)
    design = np.column_stack([z, np.ones(len(z))])
    proj = []
    for j in range(2):
        use = a == j
        bucket = (expit(z[use]) * 10).astype(int).clip(0, 9)
        w = 1 / np.bincount(bucket)[bucket]
        t = design[use]
        coef = np.linalg.solve((t.T * w) @ t, (t.T * w) @ x[use])
        x[use] -= t @ coef
        proj.append(coef)
    return x, np.stack(proj)


def pairs(d, hard, quality, seed):
    # Use same-score comparisons to learn order where it matters. Mine
    # detector-confusing backgrounds within each domain, including empty scenes.
    rng = np.random.default_rng(seed)
    y = d[:, 515] > 0
    z = d[:, 512]
    bins = np.floor((z + 3) * 2).astype(int).clip(0, 10)
    left = []
    right = []
    for group in range(11):
        pos = np.flatnonzero(y & (bins == group))
        neg = np.flatnonzero(~y & (np.abs(bins - group) <= 1))
        if not len(pos) or not len(neg):
            continue
        n = min(1800, 3 * len(pos), 5 * len(neg))
        if hard:
            w = (1 + 2 * d[neg, 516]) * np.exp(np.minimum(z[neg], 2) * 0.7)
            w = w.astype("d") / w.astype("d").sum()
        else:
            w = None
        left.append(rng.choice(pos, n, replace=True))
        right.append(rng.choice(neg, n, replace=True, p=w))
        if quality:
            good = pos[d[pos, 514] >= 0.73]
            marginal = pos[d[pos, 514] < 0.62]
            if len(good) and len(marginal):
                m = min(n // 3, len(good), len(marginal))
                left.append(rng.choice(good, m, replace=False))
                right.append(rng.choice(marginal, m, replace=False))
    i, j = np.concatenate(left), np.concatenate(right)
    strength = np.ones(len(i))
    if quality:
        strength = np.clip((d[i, 514] - d[j, 514]) * 1.5, 0.15, 1.5)
    if hard:
        strength *= 1 + 0.8 * expit(z[j]) + d[j, 516] * 0.7
    return i, j, strength / strength.sum()


def train(
    sets, hard=True, quality=True, domain=True, penalty=True, context=True, point=False, scale=0.0
):
    columns = 512 if context else 256
    rows = sets if domain else sets[:1]
    d = np.vstack(rows)
    x, proj = center(d, columns)
    groups = []
    drift = []
    offset = 0
    for j, values in enumerate(rows):
        n = len(values)
        u = x[offset : offset + n]
        if point:
            sign = 2 * values[:, 515] - 1
            signals = u * sign[:, None]
            intercept = sign * values[:, 512]
            wt = np.ones(n) / n
        else:
            a, b, wt = pairs(values, hard, quality, 420 + j)
            if scale > 0:
                # Preserve faces eligible in several nested size groups. Equal
                # total mass per height task before mixing with pooled ranking.
                normalized = []
                for h in (10, 25, 50):
                    masked = wt * (values[a, 517] >= h)
                    normalized.append(masked / max(masked.sum(), 1e-8))
                wt = (1 - scale) * wt + scale * np.mean(normalized, axis=0)
            signals = u[a] - u[b]
            intercept = values[a, 512] - values[b, 512]
        groups.append((signals, intercept.astype("d"), wt))
        if domain and penalty:
            bins = (expit(values[:, 512]) * 5).astype(int).clip(0, 4)
            drift.append(
                {
                    (b, c): u[(bins == b) & (values[:, 515] == c)].mean(0)
                    for b, c in product(range(5), (0, 1))
                    if ((bins == b) & (values[:, 515] == c)).sum() >= 12
                }
            )
        offset += n
    gap = (
        np.array([drift[0][k] - drift[1][k] for k in sorted(drift[0].keys() & drift[1].keys())])
        if drift
        else None
    )

    def loss(w):
        risks = []
        grads = []
        for diff, base, wt in groups:
            margin = base + diff @ w
            risks.append(float(wt @ np.logaddexp(0, -margin)))
            grads.append(diff.T @ (-wt * expit(-margin)))
        # Smooth worst-domain risk plus a conditional mean agreement penalty.
        mix = np.exp(5 * (np.asarray(risks) - max(risks))) if penalty else np.ones(len(risks))
        val = max(risks) + np.log(mix.mean()) / 5 if penalty else np.mean(risks)
        grad = (mix / mix.sum()) @ np.stack(grads)
        if gap is not None and len(gap):
            move = gap @ w
            val += 0.8 * np.mean(move**2)
            grad += 1.6 * gap.T @ move / len(move)
        return float(val + 0.25 * (w @ w)), grad + 0.5 * w

    res = minimize(
        loss, np.zeros(columns), method="L-BFGS-B", jac=True, options={"maxiter": 70, "ftol": 1e-10}
    )
    if not np.isfinite(res.fun) or res.fun >= loss(np.zeros(columns))[0]:
        raise ValueError(res.message)
    rms = np.sqrt(np.mean((x @ res.x) ** 2))
    w = res.x / rms
    out = ZERO.copy()
    out[:, :columns] = w
    out[:, 512:] = -(proj @ w)
    return out


def run():
    sets = [samples(k) for k in DOMAINS]
    report = {
        k: {"count": len(v), "positives": int(v[:, 515].sum()), "empty_negatives": int(v[:, 516].sum())}
        for k, v in zip(DOMAINS, sets, strict=True)
    }
    print(report, flush=True)
    filters = {}
    for h, q, d in product((0, 1), repeat=3):
        k = f"h{h}q{q}d{d}"
        filters[k] = train(sets, hard=h, quality=q, domain=d)
        print(k, flush=True)
    for k, options in [
        ("center_only", {"context": False}),
        ("pooled", {"penalty": False}),
        ("point", {"point": True, "penalty": False}),
    ]:
        filters[k] = train(sets, **options)
    np.savez(ROOT / "filters.npz", **filters)
    (OUT / "fit.json").write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    run()
