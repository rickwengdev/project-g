"""Synthesize matched control results. Keep deployment, post-hoc and new audits separate."""

import json

from .report import LABELS, OUT, read

LABELS.update(fixed="原始感受野重訓", nodistill="原始感受野重訓，移除蒸餾損失", guard="分層權重候選")
EXPERIMENTS = {"wider": "WIDER 驗證集", "oi": "Open Images", "ufdd": "UFDD"}
AXES = ("easy", "medium", "hard")


def signed(row):
    lo, hi = row.get("ci95_pp", row.get("ci95"))
    d = row.get("pp", row.get("selected_minus_pp"))
    return f"{d:+.4f} [{lo:+.4f}, {hi:+.4f}]"


def results():
    a = read("ablation")
    f = read("fixed_scores")
    n = read("nodistill_scores")
    columns = {}
    for s in EXPERIMENTS:
        base = read(s)
        entries = {k: [v["ap"] for v in row.values()] for k, row in base["results"].items()}
        entries["joint"] = entries.pop("selected")
        if s == "wider":
            for k in ("restored", "search_only"):
                entries[k] = list(a["ap"][k].values())
        for k, report in [("fixed", f), ("nodistill", n)]:
            entries[k] = [v["ap"] for v in report[s]["results"]["selected"].values()]
        columns[s] = entries
    contrasts = {}
    for s in EXPERIMENTS:
        contrasts[s] = {
            "fixed−joint": f[s]["results"]["joint"],
            "fixed−motion": f[s]["results"]["motion"],
            "nodistill−fixed": n[s]["results"]["fixed"],
            "nodistill−motion": n[s]["results"]["motion"],
        }
    return columns, contrasts


def decompose(contrasts):
    # Exact ordered contrast, not a unique causal allocation of interactions.
    result = {}
    for panel, items in contrasts.items():
        result[panel] = {}
        for k in items["fixed−joint"]:

            def contrast(name, sign, items=items, k=k):
                original = items[name][k]
                return {
                    "pp": sign * original["selected_minus_pp"],
                    "ci95": sorted(sign * x for x in original["ci95_pp"]),
                }

            terms = {
                "field": contrast("fixed−joint", -1),
                "distillation": contrast("nodistill−fixed", -1),
                "remaining": contrast("nodistill−motion", 1),
            }
            observed = read(panel)["results"]["motion"][k]
            total = observed["selected_minus_pp"]
            if abs(sum(x["pp"] for x in terms.values()) - total) > 1e-8:
                raise ValueError("Non-telescoping AP effects")
            terms["total"] = {"pp": total, "ci95": observed["ci95_pp"]}
            result[panel][k] = terms
    return result


def render():
    panels, contrasts = results()
    paths = decompose(contrasts)
    lines = [
        "# 感受野、權重與蒸餾消融",
        "",
        "[實驗結論](README.md)　[互動檢視](comparison.html)　[首輪原始資料](tables.md)",
        "",
        "AP50 欄均為百分比，Δ 欄的單位是百分點。區間使用 4,000 次配對重抽，WIDER 依事件分組，其餘按影像。各區間為單項比較。重用的留出集僅作診斷。",
    ]
    lines += [
        "",
        "## 依指定順序拆解 AP 變化",
        "",
        "依序從純定位初始化，換成原感受野的無蒸餾重訓、加回蒸餾損失，最後換成首輪擴張感受野的訓練和部署。末三項相加等於首輪總變化。各項取決於對照順序，剩餘更新同時涵蓋其餘損失和優化流程。不同資料集分開計算。",
        "",
        "| 組別 | 剩餘訓練更新 | 加回蒸餾 | 改感受野並重訓 | 首輪總變化 |",
        "|---|---:|---:|---:|---:|",
    ]
    for panel, axes in paths.items():
        for key, row in axes.items():
            if panel != "wider" and key != "overall":
                continue
            lines.append(
                "| "
                + EXPERIMENTS[panel]
                + " "
                + key
                + " | "
                + " | ".join(signed(row[k]) for k in ("remaining", "distillation", "field", "total"))
                + " |"
            )
    for s, name in EXPERIMENTS.items():
        titles = (
            ["Easy", "Medium", "Hard"]
            if s == "wider"
            else ["整體", "高 ≥50 px", "高 ≥25 px", "高 ≥10 px"]
        )
        lines += [
            "",
            "## " + name,
            "",
            "| 版本 | " + " | ".join(titles) + " |",
            "|---|" + "---:|" * len(titles),
        ]
        for k, values in panels[s].items():
            lines.append("| " + LABELS[k] + " | " + " | ".join(f"{100 * v:.4f}" for v in values) + " |")
        lines += [
            "",
            "| 差值與 95% 區間 | " + " | ".join(titles) + " |",
            "|---|" + "---:|" * len(titles),
        ]
        for label, parts in contrasts[s].items():
            aa, bb = label.split("−")
            lines.append(
                "| "
                + LABELS[aa]
                + " 減 "
                + LABELS[bb]
                + " | "
                + " | ".join(signed(item) for item in parts.values())
                + " |"
            )
    lines += [
        "",
        "## 步幅 16 的交叉診斷",
        "",
        "固定整組權重，比較膨脹率由 1 變為 2。只交換該層的分數或邊距再重新去重。下表的均值貢獻平均兩種交換順序，兩項相加等於總差。交互作用反映其中一項的效果如何依賴另一項，不能重複加入總差。",
        "",
        "| 權重 | 訊號 | ΔEasy [95% 區間] | ΔMedium [95% 區間] | ΔHard [95% 區間] |",
        "|---|---|---:|---:|---:|",
    ]
    for k, label in [("initial", "初始"), ("trained", "首輪訓練")]:
        raw = read(k + "_mechanism")
        for key, title in [
            ("score", "分數"),
            ("box", "框位置"),
            ("total", "總差"),
            ("interaction", "交互作用"),
        ]:
            lines.append(
                "| "
                + label
                + " | "
                + title
                + " | "
                + " | ".join(signed(item) for item in raw["effects"][key].values())
                + " |"
            )
    lines += [
        "",
        "## 分層更新開發集搜尋",
        "",
        "下表三個係數依序為特徵提取與共用層、分類末層、框回歸末層。0 保留初始權重，1 接受全量更新。每列與初始版比較。臉高代理來自開發圖，無法對照 WIDER 官方難度。",
        "",
        "| 係數 | Δ≥50 | Δ≥25 | Δ≥10 | ΔUFDD | 無臉誤報圖變化 | 目標值 | 合格 |",
        "|---|---:|---:|---:|---:|---:|---:|---|",
    ]
    for key, row in read("guard")["screen"].items():
        lines.append(
            "| "
            + key
            + " | "
            + " | ".join(f"{v:+.4f}" for v in row["delta_pp"])
            + f" | {row['empty_change']:+d} | {row['value']:+.4f} | "
            + ("是" if row["eligible"] else "否")
            + " |"
        )
    lines += [
        "",
        "## 分層候選與基準的配對差異",
        "",
        "| 評估組別 | 比較目標 | 候選 AP | 候選減純定位版 [95% 區間] | 候選減原始感受野重訓 [95% 區間] |",
        "|---|---|---:|---:|---:|",
    ]
    for split, label in [("wider", "公開 WIDER"), ("oi", "新 Open Images"), ("ufdd", "新 UFDD")]:
        summary = read("audit_" + split)["results"]
        for k, entry in summary["selected"].items():
            lines.append(
                f"| {label} | {k} | {100 * entry['ap']:.4f} | {signed(summary['motion'][k])} | {signed(summary['fixed'][k])} |"
            )
    lines += [
        "",
        "## 同一台 Mac 的實測成本",
        "",
        "| 版本 | 中位 ms | p95 ms | 相對純定位版變化 |",
        "|---|---:|---:|---:|",
    ]
    timing = read("timing")
    for k in ("motion", "balanced", "selected", "fixed", "nodistill", "guard"):
        entry = timing[k]
        lines.append(
            f"| {LABELS[k]} | {entry['p50_ms']:.3f} | {entry['p95_ms']:.3f} | {entry['change_pct']:+.3f}% |"
        )
    (OUT / "diagnosis.md").write_text("\n".join(lines) + "\n")
    data = {"panels": panels, "contrasts": contrasts, "labels": LABELS, "decomposition": paths}
    (OUT / "contrasts.json").write_text(json.dumps(data, indent=2, ensure_ascii=False) + "\n")


if __name__ == "__main__":
    render()
