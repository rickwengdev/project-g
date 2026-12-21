"""Post hoc diagnostics, using only already recorded fixed-pair bias summaries.

No detections, images, inference sessions, calibration fits, or reserve files
are opened by this module. The primary decision and all operators are immutable.
"""

import hashlib
import json
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

BASE = Path(__file__).resolve().parents[3]
OUT = BASE / "reports/selective"
DATA = BASE / "data/selective"
REVIEW = OUT / "review"
LOCK = OUT / "freeze.json"
PARAMS = BASE / "experiments/selective/protocol.json"
BIAS = OUT / "bias.json"
SEED = 24122028
COUNT = 1000
MIN_N = 12
EPS = 1.0e-6
STRIDES = (8, 16, 32)
AXES = "xy"
ARMS = (
    "base",
    "raw_cert",
    "cert",
    "field_raw",
    "field",
    "real_raw",
    "real",
    "both_agree",
    "flipped_field",
)
PRIMARY = ("cert", "field", "real")
RAW = dict(zip(PRIMARY, ["raw_cert", "field_raw", "real_raw"], strict=True))


def digest(p):
    with p.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def groups(state):
    models = state["models"]
    computed = sorted(
        k
        for k, m in models.items()
        if k != "y5p" and m["before"]["conv_mac"] <= 24_000_000_000
    )
    extra = sorted(state["new_models"])
    original = sorted(set(models) - {"y5p"})
    if sorted(state["eligible"]) != computed or (
        len(computed),
        len(extra),
        len(original),
    ) != (18, 5, 26):
        raise ValueError("Unexpected model denominator")
    if set(extra) != {"ys05", "ys25", "ys10", "m6n", "m6s"} or not set(extra) <= set(
        computed
    ):
        raise ValueError("Expected the five new native exports only")
    return {"primary18": computed, "new5": extra, "all26": original}


def check_rows(rows, models):
    seen = {}
    for row in rows:
        k, g, a = row["key"], row["stride"], row["axis"]
        if (
            k not in models
            or g not in STRIDES
            or a not in ("x", "y")
            or (k, g, a) in seen
        ):
            raise ValueError("Malformed or duplicate model/stride/axis")
        if (
            row["n"] <= 0
            or (row["n"] >= MIN_N) != row["reliable_count"]
            or not np.isfinite(row["truth"])
        ):
            raise ValueError("Wrong support")
        seen[k, g, a] = row["n"]
        for arm in ARMS:
            theta = models[k]["theta"][arm][STRIDES.index(g)]
            j = AXES.index(a)
            r = row[arm]
            if (
                r["accepted"] != bool(theta[j] or theta[j + 2])
                or not np.isfinite([r["proposal"], r["risk_reduction"]]).all()
            ):
                raise ValueError("Recorded intervention does not match lock")
            if arm == "base" and (r["proposal"] != 0 or r["risk_reduction"] != 0):
                raise ValueError("Expected unchanged base")
    for (k, g, a), n in seen.items():
        if seen.get((k, g, "y" if a == "x" else "x")) != n:
            raise ValueError("Horizontal/vertical support differs")


def verified_input():
    state = json.loads(LOCK.read_text())
    plan = json.loads(PARAMS.read_text())
    stamp = digest(LOCK)
    report = json.loads(BIAS.read_text())
    if (
        report["lock"] != stamp
        or report["min_pairs"] != MIN_N
        or set(report["panels"]) != set(plan["panels"])
    ):
        raise ValueError("Different bias experiment")
    hashes = {}
    for name, h in state["files"].items():
        # Prior deployment summaries play no role in this analysis.
        if name.startswith("experiments/selective/") and digest(BASE / name) != h:
            raise ValueError("Changed locked source " + name)
    for s, r in report["panels"].items():
        expected = []
        for key in sorted(state["models"]):
            prefix = f"{key}_{s}"
            cache = DATA / "bias" / (prefix + ".json")
            # Check stored provenance without ever reading the prediction artifact.
            stored = json.loads(cache.read_text())
            receipt = (DATA / "heldout" / (prefix + ".ok")).read_text().split()
            if (
                len(receipt) != 2
                or receipt[0] != stamp
                or stored["source"] != "".join(receipt)
            ):
                raise ValueError("Wrong bias source token for " + prefix)
            if any(v["key"] != key for v in stored["items"]):
                raise ValueError("Wrong weight in " + prefix)
            expected.extend(stored["items"])
            hashes[prefix] = digest(cache)
        expected.sort(key=lambda x: (x["key"], x["stride"], x["axis"]))
        if expected != r["cells"]:
            raise ValueError("Aggregate and rows disagree for " + s)
        check_rows(expected, state["models"])
    return (
        state,
        report,
        {"freeze_sha256": stamp, "bias_sha256": digest(BIAS), "items_sha256": hashes},
    )


def balanced_weight(rows, models):
    """Equal family -> equal represented checkpoint -> equal supported cell."""
    if not rows:
        return np.empty(0)
    counts = Counter(r["key"] for r in rows)
    n_family = Counter(models[k]["family"] for k in counts)
    w = np.asarray(
        [
            1
            / (len(n_family) * n_family[models[r["key"]]["family"]] * counts[r["key"]])
            for r in rows
        ]
    )
    if not np.isclose(w.sum(), 1):
        raise ValueError("Weight denominator")
    return w


def scopes():
    yield "all", STRIDES, AXES
    for a in AXES:
        yield a, STRIDES, a
    for g in STRIDES:
        yield f"s{g}", (g,), AXES
        for a in AXES:
            yield f"s{g}_{a}", (g,), a


def center_flags(rows, models, arm):
    centers = []
    for r in rows:
        params = models[r["key"]]["theta"][arm][STRIDES.index(r["stride"])]
        centers.append(params[AXES.index(r["axis"])] != 0)
    return np.asarray(centers, dtype=bool)


def offsets(rows):
    result = defaultdict(list)
    for n, r in enumerate(rows):
        result[r["stride"], r["axis"]].append(n)
    return [np.asarray(idx) for idx in result.values()]


def demean(x, w, indices):
    """Center forecasts AND observations within domain, stride and axis."""
    result = x.copy()
    for idx in indices:
        result[idx] -= np.average(x[idx], axis=0, weights=w[idx])
    return result


def donor_mean(rows, models, x, indices):
    """No truth enters the other-family proposal mean. Single-family strata are zero."""
    mean = np.zeros_like(x)
    missing = 0
    families = np.asarray([models[r["key"]]["family"] for r in rows])
    for idx in indices:
        for group in np.unique(families[idx]):
            use = idx[families[idx] != group]
            recipients = idx[families[idx] == group]
            if not len(use):
                missing += len(recipients)
                continue
            ws = balanced_weight([rows[i] for i in use], models)
            mean[recipients] = ws @ x[use]
    return mean, missing


def permutations(rows, indices, seed=SEED):
    """Same random key per model across all strata; no movement between axes."""
    idx = {k: i for i, k in enumerate(sorted({r["key"] for r in rows}))}
    n = len(rows)
    priorities = np.random.default_rng(seed).random((COUNT, len(idx)))
    p = np.empty((COUNT, n), int)
    for group in indices:
        rec = np.asarray(sorted(group, key=lambda i: rows[i]["key"]))
        j = [idx[rows[i]["key"]] for i in rec]
        p[:, rec] = rec[np.argsort(priorities[:, j], axis=1)]
    return p


def ratio(num, den):
    return float(num / den) if den > 1.0e-15 else None


def r2(actual, pred, w):
    s = ratio(w @ ((actual - pred) ** 2), w @ (actual**2))
    return float(1 - s) if s is not None else None


def metric(rows, models, arm, y, w, idx, perm):
    x = np.asarray([r[arm]["proposal"] for r in rows], dtype="d")
    motion = np.abs(x) > EPS
    valid = np.abs(y) > EPS
    real = motion & valid
    good = real & (x * y > 0)
    active = np.array([r[arm]["accepted"] for r in rows], bool)
    ctr = center_flags(rows, models, arm)
    gain = np.asarray([r[arm]["risk_reduction"] for r in rows])
    ry = demean(y, w, idx)
    rx = demean(x, w, idx)
    mean, missing = donor_mean(rows, models, x, idx)

    def rmse(b):
        return float(100 * np.sqrt(w @ ((y - b) ** 2)))

    err = rmse(x)
    # These are permutation sensitivity ranges, not significance tests.
    shuffled = np.sqrt(np.square(y[None, :] - x[perm]) @ w) * 100
    values = {
        "signed_truth_pct": float(w @ y) * 100,
        "signed_forecast_pct": float(w @ x) * 100,
        "signed_error_pct": float(w @ (x - y)) * 100,
        "mae_pct": float(w @ np.abs(x - y)) * 100,
        "rmse_pct": err,
        "r2_zero": r2(y, x, w),
        "centered_rmse_pct": float(100 * np.sqrt(w @ ((rx - ry) ** 2))),
        "centered_r2_zero": r2(ry, rx, w),
        "relative_sign_accuracy": ratio(
            w @ ((ry * rx > 0) & (np.abs(ry) > EPS) & (np.abs(rx) > EPS)),
            w @ ((np.abs(ry) > EPS) & (np.abs(rx) > EPS)),
        ),
        "center_parameter_cells": int(ctr.sum()),
        "size_only_cells": int((active & ~ctr).sum()),
        "active_axis_cells": int(active.sum()),
        "motion_cells": int(motion.sum()),
        "motion_without_center_cells": int((motion & ~ctr).sum()),
        "eligible_sign_cells": int(real.sum()),
        "correct_sign_cells": int(good.sum()),
        "nonzero_truth_cells": int(valid.sum()),
        "center_parameter_coverage": float(w @ ctr),
        "motion_coverage": float(w @ motion),
        "correct_fraction_including_abstentions": ratio(w @ good, w @ valid),
        "conditional_sign_accuracy": ratio(w @ good, w @ real),
        "center_param_sign_accuracy": ratio(w @ (good & ctr), w @ (real & ctr)),
        "conditional_rmse_pct": (
            float(100 * np.sqrt((w @ (motion * (x - y) ** 2)) / (w @ motion)))
            if motion.any()
            else None
        ),
        "applied_edge_gain": float(w @ gain),
        "active_edge_gain": ratio(w @ (active * gain), w @ active),
        "mean_peer_rmse_pct": rmse(mean),
        "mean_peer_fallback_cells": missing,
        "minus_peer_rmse_pct": err - rmse(mean),
        "opposite_rmse_pct": rmse(-x),
        "shuffle_rmse_mean_pct": float(np.mean(shuffled)),
        "shuffle_rmse_interval_pct": np.quantile(shuffled, [0.025, 0.975]).tolist(),
        "minus_shuffle_rmse_pct": err - float(np.mean(shuffled)),
        "gain_vs_baseline_rmse_pct": rmse(np.zeros_like(x)) - err,
    }
    if arm in RAW:
        before = RAW[arm]
        raw_gain = np.asarray([r[before]["risk_reduction"] for r in rows])
        raw = np.asarray([r[before]["accepted"] for r in rows], bool)
        turned = raw & ~active
        values.update(
            proposed_axis_cells=int(raw.sum()),
            gate_abstentions=int(turned.sum()),
            avoided_negative=int((turned & (raw_gain < 0)).sum()),
            lost_positive=int((turned & (raw_gain > 0)).sum()),
            unchanged_rejections=int((turned & (raw_gain == 0)).sum()),
            gain_vs_raw=float(w @ (gain - raw_gain)),
        )
    return values


def evaluate(cells, models, keys, strides, axes, arm_names=ARMS):
    included = [
        r
        for r in cells
        if r["key"] in keys and r["stride"] in strides and r["axis"] in axes
    ]
    rows = [r for r in included if r["reliable_count"]]
    supported = {r["key"] for r in rows}
    levels = len(strides) * len(axes)
    result = {
        "expected_axis_cells": len(keys) * levels,
        "no_pairs": len(keys) * levels - len(included),
        "below_12": len(included) - len(rows),
        "eligible_cells": len(rows),
        "checkpoints_with_support": len(supported),
        "families_with_support": len({models[k]["family"] for k in supported}),
        "unsupported_keys": sorted(set(keys) - supported),
        "fixed_pairs_included": int(sum(r["n"] for r in rows) // len(axes)),
        "sharing": {
            "families": sorted({models[k]["family"] for k in keys}),
            "weights": sorted(keys),
        },
    }
    result["structural_support"] = {}
    for arm in arm_names:
        value = [
            models[k]["theta"][arm][STRIDES.index(g)] for k in keys for g in strides
        ]
        centers = sum(bool(t[AXES.index(a)]) for t in value for a in axes)
        width_only = sum(
            bool(t[2 + AXES.index(a)]) and not t[AXES.index(a)]
            for t in value
            for a in axes
        )
        result["structural_support"][arm] = {
            "center_nonzero": centers,
            "size_only": width_only,
            "any": centers + width_only,
            "neither": len(keys) * levels - centers - width_only,
        }
    if not rows:
        result["metrics"] = None
        return result
    w = balanced_weight(rows, models)
    y = np.asarray([r["truth"] for r in rows], dtype="d")
    idx = offsets(rows)
    perm = permutations(rows, idx)
    result["metrics"] = {a: metric(rows, models, a, y, w, idx, perm) for a in arm_names}
    return result


def summarize(cells, state):
    models = state["models"]
    check_rows(cells, models)
    out = {}
    for group, keys in groups(state).items():
        out[group] = {
            label: evaluate(cells, models, keys, g, a) for label, g, a in scopes()
        }
        out[group]["family"] = {
            f: {
                label: evaluate(
                    cells,
                    models,
                    [k for k in keys if models[k]["family"] == f],
                    g,
                    a,
                    ("base", *PRIMARY),
                )
                for label, g, a in scopes()
                if label in ("all", "x", "y")
            }
            for f in sorted({models[k]["family"] for k in keys})
        }
    return out


def display(v, n=3):
    return "—" if v is None else f"{v:.{n}f}"


def publish(report):
    panels = report["panels"]
    rows = [
        "# 固定配對的定位偏差預測，事後補充分析",
        "",
        "這是凍結後的診斷，不改原本評分、投票或模型。只使用原版分數至少 0.5、原寬高至少 1 像素、和最佳標註的 IoU 至少 0.4 且該標註有效的已選框。原版 NMS 先選 ID，每個框的真值配對固定。沒有強制一個真值只對應一個偵測，因此下文的「配對」可能重複使用同一真值。",
        "",
        "每格是同一資料域、一份權重、一個步幅和一根軸。真值為標註中心減原中心，預測為經解碼後新中心減原中心。水平除以原寬，垂直除以原高。每格先取配對平均，只保留至少 12 對的格子。有足夠資料的拒絕格保留零修正，無配對或不足 12 對的格子另列，不當作零誤差。各家族等權，再按家族內有支持的權重等權，再按模型內有支持的格等權。",
        "",
        "R² 以零修正為基準。相對 R² 在每個域、步幅和軸分別以相同權重去除真值和預測的組內平均，再以零修正為分母。相對診斷使用真值的組平均，並非可部署模型。平均對照是同一資料域、同一步幅、同一軸的其他家族實際提議均值，若無其他家族則回退零。打亂對照在同資料域、同一步幅和同一軸間排列提議，同一權重在各層沿用相同隨機優先序。排列保留零提議。這不是雙盲重新驗收，亦非置換顯著性檢驗。",
        "",
        "位置單位為原邊長百分比。符號以 10⁻⁶ 相對邊長為零帶。條件正確率分母只有真值與實際中心移動都超過零帶的格子。含拒絕分母則為真值超過零帶的全部有支持格子。表中格數為原始計數，誤差和比率為前述加權值。",
        "",
        "[逐面板與逐家族數值](forecast.json) · [主設計稽核](design.md) · [補充計算](../../../experiments/selective/review/forecast.py)",
        "",
    ]
    for group, title in [
        ("primary18", "主組 18 份"),
        ("new5", "新加入的五份"),
        ("all26", "全體 26 份原始權重"),
    ]:
        rows += [
            "## " + title,
            "",
            "| 面板 | 軸 | 有支持格 / 全格 | 無配對 | 低於 12 | 有支持家族 | 配對數 |",
            "|---|---|---:|---:|---:|---:|---:|",
        ]
        for p, r in panels.items():
            for axis in AXES:
                c = r[group][axis]
                rows.append(
                    f"| {p} | {axis} | {c['eligible_cells']} / {c['expected_axis_cells']} | {c['no_pairs']} | {c['below_12']} | {c['families_with_support']} | {c['fixed_pairs_included']} |"
                )
        rows += [
            "",
            "| 面板 | 軸 | 方案 | 中心參數格 | 只動尺寸格 | 實際中心移動格 | 符號可判格 | 條件正確率 | 含拒絕正確率 | RMSE | 零基準 R² | 相對 R² |",
            "|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
        ]
        for p, r in panels.items():
            for axis in AXES:
                m = r[group][axis]["metrics"]
                if not m:
                    continue
                for arm in PRIMARY:
                    v = m[arm]
                    rows.append(
                        f"| {p} | {axis} | {arm} | {v['center_parameter_cells']} | {v['size_only_cells']} | {v['motion_cells']} | {v['eligible_sign_cells']} | {display(v['conditional_sign_accuracy'])} | {display(v['correct_fraction_including_abstentions'])} | {display(v['rmse_pct'])} | {display(v['r2_zero'])} | {display(v['centered_r2_zero'])} |"
                    )
        rows += [
            "",
            "| 面板 | 軸 | 方法 | 原版 RMSE | 實際 RMSE | 其他家族平均 RMSE | 打亂 RMSE 均值 | 反向 RMSE | 平均固定配對邊界風險改善 |",
            "|---|---|---|---:|---:|---:|---:|---:|---:|",
        ]
        for p, r in panels.items():
            for axis in AXES:
                m = r[group][axis]["metrics"]
                if not m:
                    continue
                for arm in PRIMARY:
                    v = m[arm]
                    rows.append(
                        f"| {p} | {axis} | {arm} | {display(m['base']['rmse_pct'])} | {display(v['rmse_pct'])} | {display(v['mean_peer_rmse_pct'])} | {display(v['shuffle_rmse_mean_pct'])} | {display(v['opposite_rmse_pct'])} | {display(v['applied_edge_gain'], 8)} |"
                    )
        rows += [""]
    (REVIEW / "forecast.md").write_text("\n".join(rows).rstrip() + "\n")


def run():
    state, report, inputs = verified_input()
    obj = {
        "version": "descriptive-fixed-pairs-v1",
        "inputs": inputs,
        "design": {
            "seed": SEED,
            "n_permutations": COUNT,
            "min_pairs_per_cell": MIN_N,
            "sign_tolerance": EPS,
            "ordering": "within model average eligible cells, within family average represented models, average represented families",
            "permutation": "Within same stride and axis. One random weight priority across strata. Means exclude own family and fall back to zero.",
            "scope": "Post-lock, no tests used to tune correction. Risk reduction is the change in per-pair squared edge error, not squared error of mean bias.",
        },
        "groups": groups(state),
        "panels": {
            s: summarize(r["cells"], state) for s, r in report["panels"].items()
        },
    }
    REVIEW.mkdir(exist_ok=True, parents=True)
    dst = REVIEW / "forecast.json"
    tmp = dst.with_suffix(".tmp")
    tmp.write_text(
        json.dumps(obj, allow_nan=False, ensure_ascii=False, separators=(",", ":"))
        + "\n"
    )
    tmp.replace(dst)
    publish(obj)
    print(
        "Verified",
        len(obj["inputs"]["items_sha256"]),
        "bias items; wrote",
        dst,
        flush=True,
    )


if __name__ == "__main__":
    run()
