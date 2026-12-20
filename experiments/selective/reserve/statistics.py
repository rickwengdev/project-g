"""Pure in-memory paired inference for the separate reserve study.

All methods share the same image draws and are compared with their own
baseline. Checkpoint and family membership are fixed across replicates.
No images, model files, annotations or scores are loaded by this module.
"""

from collections import defaultdict

import numpy as np
from scipy.sparse import csr_matrix
from scipy.stats import binom

SEED = 24122190
N = 4000
SPLITS = ("ufdd", "fddb", "mask", "oi", "dark")
METHODS = (
    "cert",
    "field",
    "real",
    "synthetic",
    "photographic",
    "contrast_field",
    "contrast_real",
)
PRIMARY_TESTS = dict(zip(METHODS, (15, 15, 15, 10, 10, 10, 10), strict=True))
NEW_FIVE = frozenset(("m6n", "m6s", "ys05", "ys25", "ys10"))
GRID = 1.0 - np.arange(1, 1001, dtype="d") / 1000


def weights(n, seed=SEED):
    """One row of ones (observed data) followed by 4000 paired draws."""
    if not isinstance(n, (int, np.integer)) or n <= 0:
        raise ValueError("Need at least one unit")
    return np.vstack(
        [np.ones(n), np.random.default_rng(seed).multinomial(n, np.full(n, 1 / n), N)]
    )


def grouped_weights(block_ids, seed=SEED):
    """Repeat each group's count on all its images, in sorted image-key order."""
    ids = np.asarray(block_ids)
    if (
        ids.ndim != 1
        or not len(ids)
        or not np.issubdtype(ids.dtype, np.integer)
        or (ids < 0).any()
    ):
        raise ValueError("Need a nonnegative block ID per image")
    groups, ix = np.unique(ids, return_inverse=True)
    return weights(len(groups), seed)[:, ix]


def _histogram(pred, gt, cut):
    if not (0 < cut <= 1) or set(pred) != set(gt) or not gt:
        raise ValueError("Threshold or image-key mismatch")
    scores = []
    matches = []
    locations = []
    counts = []
    denominator = np.empty(len(gt), "d")
    empty_fp = empty_hits = n_empty = proposed = retained = found = 0
    for i, k in enumerate(sorted(gt)):
        x = np.asarray(pred[k], dtype="d")
        b, valid = gt[k]
        b = np.asarray(b, dtype="d")
        valid = np.asarray(valid)
        if (
            x.ndim != 2
            or x.shape[1] != 5
            or not np.isfinite(x).all()
            or np.any(np.diff(x[:, 4]) > 0)
        ):
            raise ValueError("Expected finite Nx5 xywh and score, highest first")
        if (
            b.ndim != 2
            or b.shape[1] != 4
            or valid.shape != (len(b),)
            or valid.dtype.kind != "b"
            or not np.isfinite(b).all()
        ):
            raise ValueError("Malformed GT")
        if (b[valid, 2:] <= 0).any():
            raise ValueError("Degenerate valid box")
        denominator[i] = valid.sum()
        n_empty += int(not len(b))
        if not len(x):
            continue
        sc = x[:, 4]
        if np.any((sc < 0) | (sc > 1)):
            raise ValueError("Expected probabilities")
        view = sc >= 0.5
        counted = np.ones(len(x), bool)
        tp = np.zeros(len(x), bool)
        if len(b):
            lo = x[:, :2]
            hi = lo + x[:, 2:4] + 1
            tl = b[:, :2]
            br = tl + b[:, 2:] + 1
            inter = np.maximum(
                0, np.minimum(hi[:, None], br) - np.maximum(lo[:, None], tl)
            ).prod(2)
            iou = inter / np.maximum(
                (hi - lo).prod(1)[:, None] + (br - tl).prod(1) - inter, 1.0e-12
            )
            idx = np.argmax(iou, axis=1)
            hits = np.flatnonzero(iou[np.arange(len(x)), idx] >= cut)
            counted[hits] = valid[idx[hits]]
            if len(hits):
                first = hits[np.unique(idx[hits], return_index=True)[1]]
                tp[first] = valid[idx[first]]
        else:
            empty_fp += int(view.sum())
            empty_hits += int(view.any())
        proposed += len(x)
        retained += int(counted[view].sum())
        found += int(tp[view].sum())
        scores.append(sc)
        matches.append(tp)
        counts.append(counted)
        locations.append(np.full(len(x), i, np.int32))
    if denominator.sum() <= 0:
        raise ValueError("AP is undefined on a domain without valid targets")
    info = {
        "target_count": int(denominator.sum()),
        "images": len(gt),
        "empty_images": n_empty,
        "kept": int(proposed),
        "correct_at_half": found,
        "false_at_half": retained - found,
        "fp_in_empty_at_half": empty_fp,
        "empty_images_with_fp_at_half": empty_hits,
    }
    if not scores:
        info.update(ap_all_scores=0.0, score_levels=0, used_bins=0)
        return csr_matrix((len(gt), 0)), denominator, info
    sc, hit, keep, loc = map(np.concatenate, (scores, matches, counts, locations))
    # Fixed normalization is the same as the development evaluator. All
    # thresholds are frozen BEFORE resampling. Handle a flat score explicitly.
    lo, hi = sc.min(), sc.max()
    norm = (sc - lo) / (hi - lo) if hi > lo else np.ones_like(sc)
    bins = np.searchsorted(-GRID, -norm, side="left")
    distinct, ix = np.unique(bins, return_inverse=True)
    # Empty bins can be omitted: they neither alter cumulative counts nor AP.
    h = np.zeros((len(gt), len(distinct), 2), "d")
    np.add.at(h, (loc, ix), np.column_stack([keep, hit]))
    # Independently compute the observed score using a global sorted list.
    order = np.argsort(-sc, kind="stable")
    hit_cum = np.r_[0, hit[order].cumsum()]
    keep_cum = np.r_[0, keep[order].cumsum()]

    def integrate(rank):
        p = hit_cum[rank] / keep_cum[rank].clip(1)
        return float(
            np.diff(np.r_[0, hit_cum[rank]])
            @ np.maximum.accumulate(p[::-1])[::-1]
            / denominator.sum()
        )

    ranks = np.searchsorted(-norm[order], -GRID, side="right")
    info["independent_ap"] = integrate(ranks)
    ranks = np.flatnonzero(np.r_[np.diff(sc[order]) != 0, True]) + 1
    info.update(
        ap_all_scores=integrate(ranks), score_levels=len(ranks), used_bins=len(distinct)
    )
    return csr_matrix(h.reshape(len(gt), -1)), denominator, info


def _curve(pred, gt, w, cut):
    mat, den, info = _histogram(pred, gt, cut)
    draw = np.ones((1, len(gt)), "d") if w is None else np.asarray(w, "d")
    if (
        draw.ndim != 2
        or draw.shape[1] != len(gt)
        or not len(draw)
        or not np.isfinite(draw).all()
        or (draw < 0).any()
    ):
        raise ValueError("Invalid image weights")
    mass = draw @ den
    if np.any(mass <= 0):
        raise ValueError("A draw contains no valid target. Do not impute zero AP.")
    n_bins = mat.shape[1] // 2
    rows = np.zeros(len(draw))
    if n_bins:
        for start in range(0, len(draw), 128):
            span = slice(start, start + 128)
            block = draw[span]
            h = (mat.T @ block.T).T.reshape(len(block), n_bins, 2)
            keep, hit = h.cumsum(1).transpose(2, 0, 1)
            p = hit / keep.clip(1)
            prec = np.maximum.accumulate(p[:, ::-1], axis=1)[:, ::-1]
            rows[span] = (h[:, :, 1] * prec).sum(axis=1) / mass[span]
    if np.all(draw[0] == 1):
        np.testing.assert_allclose(
            rows[0], info.get("independent_ap", 0.0), atol=1.0e-10, rtol=0
        )
    info.pop("independent_ap", None)
    if not np.isfinite(rows).all() or (rows < 0).any() or (rows > 1 + 1.0e-12).any():
        raise ArithmeticError("AP outside [0,1]")
    return rows, info


def measure(pred, gt, w=None, cut=0.5):
    """Image order is sorted(gt); yields raw AP fractions, not percentages."""
    return _curve(pred, gt, w, cut)[0]


def interval(v):
    """One-sided lower bounds for four prespecified comparison counts, in pp."""
    v = np.asarray(v, dtype="d")
    if v.shape != (N + 1,) or not np.isfinite(v).all():
        raise ValueError("Expected observed value and 4000 paired replicates")
    y = v[1:]
    out = {
        "pp": float(v[0]),
        "ci95": np.quantile(y, [0.025, 0.975]).tolist(),
        "bootstrap_sd_pp": float(y.std(ddof=1)),
        "positive_draw_fraction": float(np.mean(y > 0)),
    }
    for count in (10, 15, 20, 35):
        out["lower" + str(count)] = float(np.quantile(y, 0.05 / count))
    return out


def reliability(v, count):
    """Monte Carlo sensitivity of an empirical percentile, never a second clinical CI."""
    if count not in (10, 15, 20, 35):
        raise ValueError("Unsupported family")
    v = np.asarray(v, dtype="d")
    if v.shape != (N + 1,) or not np.isfinite(v).all():
        raise ValueError("Malformed paired bootstrap")
    a = np.sort(v[1:])
    q = 0.05 / count
    lo, hi = binom.ppf([0.025, 0.975], len(a), q).astype(int)
    # Distribution-free order-statistic bracket: X_(lo), X_(hi+1).
    # With 4,000 replicates and the declared q values these are finite.
    low = float(a[lo - 1]) if lo > 0 else None
    high = float(a[hi]) if hi < len(a) else None
    return {
        "tests": count,
        "tail_probability": q,
        "expected_tail_count": len(a) * q,
        "nonpositive_draws": int((a <= 0).sum()),
        "rank_bracket_1based": [int(lo), int(hi) + 1],
        "quantile_mc_bracket_pp": [low, high],
        "quantile_sign_stable": bool(
            (low is not None and low > 0) or (high is not None and high <= 0)
        ),
    }


def pair(outputs, gt, w, refused, methods=METHODS):
    """outputs[arm][image_id] -> Nx5. Returns point tables and paired AP arrays."""
    methods = tuple(methods)
    if "base" not in outputs or "base" in methods or len(set(methods)) != len(methods):
        raise ValueError("Expected base plus distinct methods")
    if not np.array_equal(np.shape(w), (N + 1, len(gt))) or not np.all(
        np.asarray(w)[0] == 1
    ):
        raise ValueError("Missing point row or wrong draw count")
    report = {}
    arrays = {}
    for a in ["base", *sorted(set(outputs) - {"base"})]:
        if a in methods and a not in refused:
            raise ValueError("Every present primary method needs a refusal flag")
        reject = refused.get(a, False)
        if not isinstance(reject, (bool, np.bool_)):
            raise TypeError("Use an explicit boolean refusal flag")
        p = outputs[a]
        if set(p) != set(gt):
            raise ValueError("Wrong prediction IDs")
        if a != "base":
            different = sum(not np.array_equal(p[k], outputs["base"][k]) for k in p)
            if reject and different:
                raise ValueError(
                    "A refused detector must return the exact original rows"
                )
        else:
            different = 0
            if reject:
                raise ValueError("The original cannot be a refusal")
        paired = a == "base" or a in methods
        if a != "base" and not different:
            rec = dict(report["base"])
            first = arrays["base"]
            strict = arrays["base_75"]
        else:
            first, rec = _curve(p, gt, w if paired else None, 0.5)
            strict, _ = _curve(p, gt, w if paired else None, 0.75)
        rec.update(
            ap50=float(first[0]),
            ap75=float(strict[0]),
            refused=bool(reject),
            changed_frames=int(different),
            delta_pp=float((first[0] - arrays.get("base", first)[0]) * 100),
            delta75_pp=float((strict[0] - arrays.get("base_75", strict)[0]) * 100),
        )
        if paired:
            arrays[a] = first
            arrays[a + "_75"] = strict
            rec["delta"] = interval(100 * (first - arrays["base"]))
            rec["strict"] = interval(100 * (strict - arrays["base_75"]))
        else:
            rec.pop("delta", None)
            rec.pop("strict", None)
        report[a] = rec
    return report, arrays


def _family(families, k):
    return families(k) if callable(families) else families[k]


def balanced(values, keys, families):
    """First average weights within families, then average represented families."""
    groups = defaultdict(list)
    for k in keys:
        groups[_family(families, k)].append(values[k])
    if not groups:
        raise ValueError("Undefined macro without represented families")
    return np.mean([np.mean(v, axis=0) for _, v in sorted(groups.items())], axis=0)


def summary(items, samples, main, families, methods=METHODS):
    """items[key] = pair(...)[0]; samples[key] = pair(...)[1]."""
    main = tuple(main)
    methods = tuple(methods)
    if (
        not main
        or len(set(main)) != len(main)
        or set(items) != set(samples)
        or not set(main) <= set(items)
    ):
        raise ValueError("Invalid primary or sample membership")
    if {"y5p", "yv2"} & set(main):
        raise ValueError(
            "Derived and engineering controls cannot be counted in the primary set"
        )
    if any("base" not in tab for tab in items.values()):
        raise ValueError("Missing baseline")
    for k in main:
        missing = set(methods) - set(items[k])
        if missing:
            raise ValueError(f"Missing primary arm on {k}: {missing}")
    arms = sorted({a for tab in items.values() for a in tab})

    def record(keys, a, primary=False):
        usable = [k for k in keys if a in items[k]]
        if not usable:
            return None
        fam = sorted({_family(families, k) for k in usable})

        def avg(field):
            return float(
                balanced({k: items[k][a][field] for k in usable}, usable, families)
            )

        v = {f: avg(f) for f in ("ap50", "ap75", "delta_pp", "delta75_pp")}
        v.update(weights=len(usable), families=len(fam), keys=usable)
        # Always state the comparator on identical support. Active-only
        # numbers are descriptive and may change the family composition.
        v["baseline_ap50"] = float(
            balanced({k: items[k]["base"]["ap50"] for k in usable}, usable, families)
        )
        v["baseline_ap75"] = float(
            balanced({k: items[k]["base"]["ap75"] for k in usable}, usable, families)
        )
        if a not in methods:
            return v

        def curve(suffix=""):
            values = {
                k: np.asarray(samples[k][a + suffix])
                - np.asarray(samples[k]["base" + suffix])
                for k in usable
            }
            for k, y in values.items():
                if y.shape != (N + 1,) or not np.isfinite(y).all():
                    raise ValueError("Wrong draw count or non-finite weight result")
                if items[k][a]["refused"] and np.any(y != 0):
                    raise ValueError("A refusal changed a resampled curve")
                if (
                    abs(
                        100 * y[0] - items[k][a]["delta75_pp" if suffix else "delta_pp"]
                    )
                    > 1.0e-9
                ):
                    raise ValueError("Observed weight and sample disagree")
            return balanced(values, usable, families) * 100

        gains = curve()
        v["gain"] = interval(gains)
        v["strict"] = interval(curve("_75"))
        if primary:
            v["mc"] = {
                str(count): reliability(gains, count) for count in (10, 15, 20, 35)
            }
        model_delta = {k: items[k][a]["delta_pp"] for k in usable}
        family_delta = {
            g: float(
                np.mean(
                    [v for k, v in model_delta.items() if _family(families, k) == g]
                )
            )
            for g in fam
        }
        worst = min(model_delta, key=model_delta.get)
        worst_family = min(family_delta, key=family_delta.get)
        updated = sum(not items[k][a]["refused"] for k in usable)
        wins = sum(x > 0 for x in model_delta.values())
        losses = sum(x < 0 for x in model_delta.values())
        v.update(
            updated=updated,
            refused=len(usable) - updated,
            coverage=updated / len(usable),
            weight_wins=wins,
            weight_losses=losses,
            ties=len(usable) - wins - losses,
            win_rate=wins / len(usable),
            family_wins=sum(d > 0 for d in family_delta.values()),
            family_win_rate=sum(d > 0 for d in family_delta.values()) / len(fam),
            balanced_weight_win_rate=float(
                balanced(
                    {k: float(d > 0) for k, d in model_delta.items()}, usable, families
                )
            ),
            worst={
                "key": worst,
                "pp": model_delta[worst],
                "family": worst_family,
                "family_pp": family_delta[worst_family],
            },
        )
        if all("changed_frames" in items[k][a] for k in usable):
            v["weights_with_changed_frames"] = sum(
                items[k][a]["changed_frames"] > 0 for k in usable
            )
        return v

    def one(keys, is_main=False):
        out = {}
        for a in arms:
            v = record(keys, a, is_main)
            if v is None:
                continue
            if a in methods:
                live = [k for k in keys if a in items[k] and not items[k][a]["refused"]]
                v["active"] = record(live, a) if live else None
            out[a] = v
        return out

    regular = sorted(set(items) - {"y5p", "yv2", "slim1"})
    novel = sorted(set(regular) & NEW_FIVE)
    old = sorted(set(regular) - NEW_FIVE - {"yolo12l"})
    main_families = sorted({_family(families, k) for k in main})
    by_family = {
        g: one([k for k in main if _family(families, k) == g]) for g in main_families
    }
    return {
        "primary": one(list(main), True),
        "all_originals": one(regular),
        "new5": one(novel),
        "prior20": one(old),
        "extra": {k: one([k]) for k in sorted(set(items) - set(regular))},
        "eligible_families": by_family,
        "models": items,
    }


def decision(panels_out, main, methods=METHODS):
    """Preserve A-C, D-E, F-G test families. Add D-G and all-seven sensitivity."""
    if set(panels_out) != set(SPLITS):
        raise ValueError("Exactly five panels required")
    result = {}
    main = tuple(main)
    for a in methods:
        tests = PRIMARY_TESTS[a]
        gates = {}
        for s, p in panels_out.items():
            v = p["primary"][a]
            if v["weights"] != len(main) or set(v["keys"]) != set(main):
                raise ValueError("Primary denominator drift")
            by_family = p["eligible_families"]
            positive = sum(x[a]["delta_pp"] > 0 for x in by_family.values())
            gates[s] = {
                "gain": v["gain"]["lower" + str(tests)] > 0,
                "majority": positive > len(by_family) / 2,
                "ap75": v["delta75_pp"] >= -1.0,
                "coverage": v["updated"] > len(main) / 2,
            }
        passed = all(all(g.values()) for g in gates.values())

        def passes(n, method=a, panel_gates=gates):
            return all(
                all(x for key, x in panel_gates[s].items() if key != "gain")
                and p["primary"][method]["gain"]["lower" + str(n)] > 0
                for s, p in panels_out.items()
            )

        result[a] = {
            "tests": tests,
            "gates": gates,
            "pass": passed,
            "pass20": passes(20) if tests == 10 else None,
            "pass35": passes(35),
        }
    return result
