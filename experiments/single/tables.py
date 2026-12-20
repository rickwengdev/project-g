"""Render the measurements and paired uncertainty directly from aggregate reports."""

import json

from .dataset import HERE, OUT


def read(name):
    return json.loads((OUT / f"{name}.json").read_text())


def fmt(diff, interval):
    return f"{diff:+.3f} [{interval[0]:+.3f}, {interval[1]:+.3f}]"


def viewer():
    data = {}
    for key in ("scrfd34plain", "scrfd34", "scrfd10"):
        runs = {}
        timing = read(f"{key}_timing")
        times = {name: v["p50_ms"] for name, v in timing.items() if isinstance(v, dict)}
        for name in (
            ["plain"] if key == "scrfd34plain" else ["center", "folded", "margin", "directional"]
        ):
            suffix = {"plain": "_center", "folded": ""}.get(name, "_" + name)
            items = read(f"{key}{suffix}_ablation")
            runs[name] = {
                k: {
                    level: [row["ap"][level] * 100, d["pp"], *d["ci95"]]
                    for level, d in row["minus_original"].items()
                }
                for k, row in items.items()
            }
        data[key] = {"time": times, "runs": runs}
    template = (HERE / "viewer.html").read_text()
    (OUT / "ablation.html").write_text(
        template.replace("__AGGREGATES__", json.dumps(data, allow_nan=False).replace("<", r"\u003c"))
    )


def main():
    lines = [
        "# 完整消融與部署數據",
        "",
        "AP 以百分比表示。差值與 95% 區間的單位是百分點。每一列都與同一骨幹的原版比較。固定每組的分數正規化，依 WIDER 的 61 個事件類別成對重抽 2,000 次。探索性比較未調整多重檢定。",
        "",
    ]
    for key in ("scrfd34plain", "scrfd34", "scrfd10"):
        plain = key == "scrfd34plain"
        title = "SCRFD-34G 無關鍵點" if plain else f"SCRFD-{key[5:]}G 有關鍵點"
        lines.extend(
            [
                f"## {title}",
                "",
                "### 匯出 ONNX 完整驗證與輪替計時",
                "",
                "| 版本 | Easy | Medium | Hard | Hard 差值 [95% 區間] | p50 ms | p95 ms | p50 變化 % [95% 區間] |",
                "|---|---:|---:|---:|---:|---:|---:|---:|",
            ]
        )
        timing = read(f"{key}_timing")
        tags = ("original", "center") if plain else ("original", "folded", "margin", "center")
        for tag in tags:
            prefix = "center" if tag == "original" else tag
            metrics = read(f"{key}_{prefix}")["metrics"]
            hard = metrics["hard"]
            delta = "—" if tag == "original" else fmt(hard["pp"], hard["ci95_pp"])
            col = "control" if tag == "original" else "deployed"
            ap = " | ".join(f"{100 * m[col]:.3f}" for m in metrics.values())
            t = timing[tag]
            time = "—" if tag == "original" else fmt(t["delta_p50_pct"], t["ci95_pct"])
            lines.append(f"| {tag} | {ap} | {delta} | {t['p50_ms']:.3f} | {t['p95_ms']:.3f} | {time} |")
        links = [f"[延遲明細]({key}_timing.json)"]
        links.extend(f"[{tag}]({key}_{tag}.json)" for tag in tags[1:])
        lines += ["", " · ".join(links), ""]
        experiments = (
            [("_center", "E　無關鍵點等算力比較，探索")]
            if plain
            else [
                ("", "A　分數與框聯合修正，預先指定"),
                ("_margin", "B　IoU 邊界與分數偏移，探索"),
                ("_center", "C　等寬高中心修正，探索"),
                ("_directional", "D　直接最佳化中心越過 IoU 門檻的機率，探索"),
            ]
        )
        for suffix, desc in experiments:
            prefix = key + suffix
            lines.extend(
                [
                    f"### {desc}",
                    "",
                    f"[開發集選擇]({prefix}_selection.json) · [所有區間]({prefix}_ablation.json)",
                    "",
                    "| 運算設定 | Easy | Medium | Hard | ΔEasy | ΔMedium | ΔHard [95% 區間] | selected 減本列 Hard [95% 區間] |",
                    "|---|---:|---:|---:|---:|---:|---:|---:|",
                ]
            )
            for label, r in read(f"{prefix}_ablation").items():
                ap = " | ".join(f"{v * 100:.3f}" for v in r["ap"].values())
                d = r["minus_original"]
                h = d["hard"]
                a = r["selected_minus_arm"]["hard"]
                lines.append(
                    f"| {label} | {ap} | {d['easy']['pp']:+.3f} | {d['medium']['pp']:+.3f} | {fmt(h['pp'], h['ci95'])} | {fmt(a['pp'], a['ci95'])} |"
                )
            lines.append("")
        if plain:
            lines.extend(
                [
                    "E 使用實際匯出圖獨立評分原版和選定版本。上方消融表中的反算誤差另見[數值核對](scrfd34plain_center_recovery.json)。",
                    "",
                ]
            )
            continue
        lines += [
            "### 額外保留樣本與定位檢查",
            "",
            "下表左半為保留樣本的三組最小標註高度，右半為驗證集 Hard 的三個配對門檻。數字均為 AP 百分比。",
            "",
            "| 設定 | ≥50 px | ≥25 px | ≥10 px | IoU 0.50 | IoU 0.60 | IoU 0.75 |",
            "|---|---:|---:|---:|---:|---:|---:|",
        ]
        hold = read(f"{key}_reserve")
        diag = read(f"{key}_mechanism")
        for label in ("original", "bias", "selected", "unrestricted", "original_nms"):
            left = (
                " | ".join(f"{100 * s:.3f}" for s in hold["ap"][label])
                if label in hold["ap"]
                else "— | — | —"
            )
            right = " | ".join(
                f"{100 * entry[label]['hard']:.3f}" for entry in diag["overlap_sensitivity"].values()
            )
            lines.append(f"| {label} | {left} | {right} |")
        lines += ["", f"[保留集]({key}_reserve.json) · [凍結 NMS 和配對差值]({key}_mechanism.json)", ""]
    lines.extend(
        [
            "以上消融由單次原始輸出的 FP32 重算取得。A、B、C 另有完整匯出驗證。相同權重只算一次並保留別名。設定定義見[實作說明](../../experiments/single/README.md)。",
            "",
        ]
    )
    (OUT / "tables.md").write_text("\n".join(lines))
    viewer()


if __name__ == "__main__":
    main()
