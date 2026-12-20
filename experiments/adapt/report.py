"""Evidence dashboard, compact paper tables and machine-readable exports."""

import csv
import json

import numpy as np

from experiments.l4.registry import family
from experiments.robust.data import digest

from .build import verify
from .core import DIRECT, EXTRA, FILES, HERE, LOCK, ORIGINAL, OUT, PLAN
from .panels import LOCK as PANEL_LOCK
from .panels import SPLITS

LABELS = {"ufdd": "UFDD", "oi": "Open Images", "fddb": "FDDB", "extra": "Make ML 口罩"}
ORDER = sorted(FILES, key=lambda k: (family(k), k))
TITLES = [
    "原始模型",
    "A 純權重",
    "A 僅移位",
    "A 僅排序",
    "前輪固定全修正",
    "前輪固定位移",
    "來源家族等權",
    "打亂權重描述",
    "停用結構信任",
    "停用尺度保護",
    "舊解碼投影",
    "B 中心位移",
    "B 尺度",
    "B 排序",
    "B 位移與尺度",
    "B 位移與排序",
    "B 尺度與排序",
    "B 跨家族學習",
]
ARMS = dict(zip(PLAN["controls"], TITLES, strict=True))


def read(name):
    return json.loads((OUT / (name + ".json")).read_text())


def interval(obj):
    a, b = obj["ci95_pp"]
    return f"{obj['pp']:+.3f} [{a:+.3f}, {b:+.3f}]"


def dataset():
    versions = verify()["models"]
    blind = read("blind")
    public = read("public")
    clock = read("timing")
    rot = read("rotation")
    diag = read("diagnosis")
    refs = {
        blind["freeze"],
        clock["lock"],
        rot["freeze"],
        diag["freeze"],
        public["lock"],
        read("ambiguity")["lock"],
        read("probe")["freeze"],
        read("nonnegative")["freeze"],
    }
    if refs != {digest(LOCK)} or set(public["models"]) != set(FILES):
        raise ValueError("Missing public weights, or mixed experiment receipts")
    info = {}
    for k in ORDER:
        m = versions[k]
        info[k] = {
            "family": family(k),
            "mac": m["before"]["conv_mac"] / 1.0e9,
            "matmul": m["before"]["matmul_mac"] / 1.0e9,
            "vote": k in ORIGINAL,
            "theta": {a: m["parameters"][a] for a in DIRECT},
            "sourceCount": len(m["sources"]),
            "time": clock["models"][k],
            "changed": {a: len(m[a]["changed"]) for a in DIRECT},
        }
    splits = json.loads(PANEL_LOCK.read_text())["panels"]
    return {
        "info": info,
        "data": blind["panels"],
        "decision": blind["decision"],
        "splits": splits,
        "arms": ARMS,
        "rotation": rot["panels"],
        "public": public["models"],
        "diag": {
            s: {k: r["projection"] for k, r in panel["models"].items()}
            for s, panel in diag["panels"].items()
        },
    }


def export(d):
    with (OUT / "results.csv").open("w", encoding="utf-8-sig", newline="") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(
            [
                "domain",
                "architecture",
                "weight",
                "in_primary",
                "method",
                "source",
                "AP50_pct",
                "AP75_pct",
                "delta50_pp",
                "delta75_pp",
                "TP_at_half",
                "FP_at_half",
                "empty_frames_with_FP",
                "proposals",
                "kept",
            ]
        )
        for s, p in d["data"].items():
            for k in ORDER:
                rows = p["models"][k]
                for arm in ARMS:
                    v = rows[arm]
                    engine = (
                        "direct"
                        if arm in DIRECT
                        else ("original" if arm == "base" else "replay")
                    )
                    w.writerow(
                        [
                            s,
                            family(k),
                            k,
                            k in ORIGINAL,
                            arm,
                            engine,
                            v["ap50"] * 100,
                            v["ap75"] * 100,
                            (v["ap50"] - rows["base"]["ap50"]) * 100,
                            (v["ap75"] - rows["base"]["ap75"]) * 100,
                            v["correct_at_half"],
                            v["false_at_half"],
                            v["empty_images_with_fp_at_half"],
                            v["proposals"],
                            v["kept"],
                        ]
                    )
    with (OUT / "rotation.csv").open("w", newline="") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(["domain", "source", "target", "same_family", "AP50_change_pp"])
        for s, p in d["rotation"].items():
            for src in ORIGINAL:
                for k in ORDER:
                    w.writerow(
                        [
                            s,
                            src,
                            k,
                            family(src) == family(k),
                            p["destination_rows"][k][src],
                        ]
                    )
    with (OUT / "wider.csv").open("w", newline="") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(
            [
                "weight",
                "conv_G",
                "matmul_G",
                "method",
                "cache",
                "easy_pct",
                "medium_pct",
                "hard_pct",
                "coreml_p50_ms",
                "coreml_p95_ms",
            ]
        )
        for k in ORDER:
            v = d["public"][k]
            q = d["info"][k]
            for a in ("base", *DIRECT):
                t = q["time"][a]
                w.writerow(
                    [
                        k,
                        q["mac"],
                        q["matmul"],
                        a,
                        a == "base" and v["cached"],
                        *[100 * v[a][lev] for lev in ["easy", "medium", "hard"]],
                        t["p50_ms"],
                        t["p95_ms"],
                    ]
                )
    raw = json.dumps(d, separators=(",", ":"), ensure_ascii=False, allow_nan=False)
    (OUT / "comparison.html").write_text(
        (HERE / "view.html").read_text().replace("__DATA__", raw)
    )


def gate(x):
    return "通過" if x else "未通過"


def findings(d):
    panels = d["data"]
    decision = d["decision"]
    meta = d["info"]
    diag = read("diagnosis")
    cone = read("nonnegative")
    cond = read("probe")
    amb = read("ambiguity")["model_panels"]
    lines = [
        "# 只讀預訓練權重能否改善跨域人臉偵測？",
        "",
        "[互動比較](comparison.html)　[完整消融](results.csv)　[來源互換](rotation.csv)　[WIDER 與延遲](wider.csv)　[轉換工具](../../output/adapt/weight-transfer.zip)　[重現步驟](../../experiments/adapt/README.md)",
        "",
        "[中文研究稿](../../output/pdf/adaptive-head-study-zh.pdf)　[可編輯版本](../../output/pdf/adaptive-head-study-zh.html)",
        "",
        f"**主要結果**　A 純權重版{gate(decision['pure']['passes'])}，B 跨家族學習版{gate(decision['adapt']['passes'])}。目標權重資訊的獨立貢獻{gate(decision['weight_specific'])}預設檢驗。保留原有部署預設。",
        "",
        "A 從原有卷積權重、偏置與解碼定義推導中心偏移和分數衰減，完全不用校正影像、標註或來源專家。B 在其他家族的舊標註上學習，部署時僅從目標權重讀取特徵。B 對每個目標排除其整個家族，屬於家族交叉驗證。A 與 B 的預訓練骨幹本身仍可能來自監督訓練。",
        "",
        "## 共同主測試",
        "",
        "主估計涵蓋八個架構系列的 20 份原始權重。每個家族內先平均，再讓八個家族等權。每一列為相對同一權重原版的差值，單位是 AP 百分點。方括號為單項 95% 配對區間。各面板按圖片重抽 4,000 次，每次對所有模型重用同一抽樣。區間反映受測圖片的不確定性，不含模型抽樣或預訓練的不確定性。",
        "",
        "| 面板 | 方法 | AP50 差值 [95%] | 校正下界 | 正向家族 | AP75 差值 [95%] |",
        "|---|---|---:|---:|---:|---:|",
    ]
    for s, p in panels.items():
        for a in DIRECT:
            r = p["macro"][a]
            lines.append(
                f"| {LABELS[s]} | {ARMS[a]} | {interval(r['vs_base'])} | {r['vs_base']['lower8_pp']:+.3f} | {len(p['positive_families'][a])}/8 | {interval(r['strict_vs_base'])} |"
            )
    lines += [
        "",
        "主條件按兩方法 × 四面板共八個單側比較校正，使用 0.05 / 8 分位數。每組都須下界大於零、至少五個家族上升，且 AP75 平均退步不可超過 1 個百分點。這些是[事前設定的研究門檻](../../experiments/adapt/protocol.json)，不等於期刊收錄規定。",
        "",
        "四組各 256 張，共 1,024 張、2,373 個有效框、273 張未標註臉的空圖。已依 ID、既有影像檔案雜湊與新圖解碼雜湊核對。UFDD、Open Images、FDDB 屬本專案用過的資料域，只有圖片是新留出。Make ML 口罩圖是新加入的資料域，三種標註視為同一個人臉類別，可能有未標註的背景人物。FDDB 使用未裁切的橢圓外接矩形，不能解讀為官方 ROC。公開權重的第三方預訓練重疊、相同人物及近似照片無法全面排除。詳見[面板來源](panels/README.md)。",
        "",
        "## 是權重資訊在發揮作用嗎？",
        "",
        "B 減各控制組，正數代表 B 較高。等權組停用相似度與結構信任，保留家族均衡及尺度規則。打亂組保留目標的結構信任，僅打亂來源描述子與專家之間的配對。前兩組各四次比較共同校正，須全部下界高於零，才能把效果歸因於跨權重資訊。",
        "",
        "| 面板 | B − 等權 [95%] | 下界 | B − 打亂 [95%] | 下界 | B − 舊投影 | B − 無尺度保護 |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for s, p in panels.items():
        b = p["macro"]["adapt"]
        c = [
            interval(b["vs_" + k]) + f" | {b['vs_' + k]['lower8_pp']:+.3f}"
            for k in ("equal", "shuffle")
        ]
        lines.append(
            "| "
            + LABELS[s]
            + " | "
            + " | ".join(c)
            + f" | {b['vs_legacy_projection']['pp']:+.3f} | {b['vs_no_guard']['pp']:+.3f} |"
        )
    lines += [
        "",
        "## 消融",
        "",
        "原版來自原始偵測輸出。DFL 診斷圖額外讀取邊界 logits，未將該探針部署。完整 A、B 對全部新圖分別執行實體轉換後的 ONNX，其餘十五項由已凍結的原始讀出重放。表中為主估計 AP50 差值。控制組重合時保留相同的結果。",
        "",
        "| 版本 | UFDD | Open Images | FDDB | Make ML |",
        "|---|---:|---:|---:|---:|",
    ]
    for key, title in ARMS.items():
        lines.append(
            "| "
            + title
            + " | "
            + " | ".join(f"{panels[s]['macro'][key]['ap50_pp']:+.3f}" for s in SPLITS)
            + " |"
        )
    worst = max(
        abs(model[a]["replay_gap_pp"])
        for p in panels.values()
        for model in p["models"].values()
        for a in DIRECT
    )
    gates = read("freeze")["models"]
    closed = sum(not np.any(r["analysis"]["gate"]) for r in gates.values())
    lines += [
        "",
        f"實體兩版與其離線重放的 AP50 最大絕對差為 {worst:.6f} 個百分點。尺度保護在 {closed}/22 份模型把所有尺寸係數設為零，意義是大多數模型選擇不改尺度。局部投影或選框變化仍可能改變實際寬高。",
        "",
        "將 B 的中心、尺寸、排序三項依全部六種順序逐步加入，再取各自平均邊際增益。三項之和等於完整差值。最後一欄是五個來源重抽版本的跨家族 AP50 差值範圍，僅測擬合敏感度，沒有重訓五次骨幹。",
        "",
        "| 面板 | 中心 | 尺寸 | 排序 | 五次來源重抽 |",
        "|---|---:|---:|---:|---:|",
    ]
    for s, p in panels.items():
        v = p["components"]["ap50"]
        seed = diag["panels"][s]["seed_macro_pp"]
        lines.append(
            f"| {LABELS[s]} | {v['center']:+.3f} | {v['scale']:+.3f} | {v['rank']:+.3f} | {min(seed):+.3f} ～ {max(seed):+.3f} |"
        )
    lines += [
        "",
        "## 非線性解碼的投影誤差",
        "",
        "固定 B 的幾何參數與入選候選，關閉分數調整，逐邊比較解碼後的框和理想位移。下表為原版權重與各資料域的相對邊界 RMSE 中位數，單位是框邊長百分比。誤差降低只表示執行得更接近指定變換，真正 AP 仍要與舊投影比較。[非線性解碼方法及合成壓測](project/README.md)",
        "",
        "| 解碼族 | 舊版 | 本輪 |",
        "|---|---:|---:|",
    ]
    for k, r in diag["projection_median"].items():
        lines.append(f"| {k} | {r['old']:.5f} | {r['new']:.5f} |")
    lines += [
        "",
        "## 換來源後的穩定性",
        "",
        "每次保留一個來源專家，再對每個目標套用相同的信任和尺度保護。20 個來源 × 22 個目標 × 四面板為 1,760 項重放。摘要排除兩組補充模型，共 56 個有方向的跨家族對比。不同列共用影像與預訓練權重，不能視為獨立重複研究。12 次描述子排列僅作敏感度檢查，第一個固定排列才是主對照。",
        "",
        "| 面板 | 進步方向 | 跨家族 | 同家族其他權重 | 自身 | 打亂後範圍 |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for s, r in d["rotation"].items():
        null = r["shuffle_macro_pp"]
        lines.append(
            f"| {LABELS[s]} | {r['between_positive']}/56 | {r['between_family_mean']:+.3f} | {r['within_family_other']:+.3f} | {r['diagonal']:+.3f} | {min(null):+.3f} ～ {max(null):+.3f} |"
        )
    lines += [
        "",
        "## 額外權重與推論算力",
        "",
        "yolo12l 是本輪新加入的額外權重。它不進入來源池、不參與主估計，其家族也不作為它的訓練來源。y5p 為 yolo5m 的衍生模型，只作對照。另查得一份 YOLO11m 匯出雖然檔案 SHA 不同，全部 113 個卷積核及 112 個偏置的值皆相同，故[未重複計入](prior/alternate_export.json)。",
        "",
        "| 額外模型 | 方法 | UFDD | Open Images | FDDB | Make ML |",
        "|---|---|---:|---:|---:|---:|",
    ]
    for k in (EXTRA, "y5p"):
        for a in DIRECT:
            lines.append(
                f"| {k} | {ARMS[a]} | "
                + " | ".join(
                    f"{panels[s]['models'][k][a]['vs_base']['pp']:+.3f}" for s in SPLITS
                )
                + " |"
            )
    lines += [
        "",
        "所有對照均為相對各自原始權重的單骨幹、640×640、一次前向。圖的節點、屬性、參數形狀、Conv 與 MatMul 乘加數均未改變。驗證轉換前後輸出層張量以外的圖完全相同。候選數及非極大值抑制成本仍可能改變。",
        "",
        "24G 卷積預算內有 14 份，其中主估計的原始權重有 13 份。其餘八份只作遷移壓測。下表只取主估計中不超過 24G 的權重，依留存的家族平均。",
        "",
        "| 方法 | UFDD | Open Images | FDDB | Make ML |",
        "|---|---:|---:|---:|---:|",
    ]
    for a in DIRECT:
        lines.append(
            "| "
            + ARMS[a]
            + " | "
            + " | ".join(f"{panels[s]['under24'][a]['ap50_pp']:+.3f}" for s in SPLITS)
            + " |"
        )
    lines += [
        "",
        "## WIDER FACE 公開驗證與實機延遲",
        "",
        "每格是 Easy / Medium / Hard AP50 百分比。WIDER 使用 3,226 張公開驗證圖，NVIDIA L4 執行。兩個候選都逐一完整執行。星號表示該原版沿用前輪相同 GPU、執行庫與模型雜湊的公開分數，其餘原版重跑。未送交官方隱藏測試。最後一欄是 M1 Pro 的 Core ML 中位毫秒數。",
        "",
        "| 權重 | 卷積 G | 原版 | A | B | 原版 / A / B ms |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for k in ORDER:
        pub = d["public"][k]
        ms = meta[k]["time"]
        triple = ("base", *DIRECT)
        results = [
            " / ".join(f"{100 * pub[a][lvl]:.3f}" for lvl in ["easy", "medium", "hard"])
            for a in triple
        ]
        row = [
            k + ("∗" if pub["cached"] else ""),
            f"{meta[k]['mac']:.4f}",
            *results,
            " / ".join(f"{ms[m]['p50_ms']:.2f}" for m in triple),
        ]
        lines.append("| " + " | ".join(row) + " |")
    lines += [
        "",
        "測速用同一批 60 張預解碼影像，每個模型先暖機六張，再以三版的六種執行順序各跑十張，計入前處理、解碼與 NMS。以下的中位變動是先算每一份權重的延遲變動率，再取 22 份的中位數。沒有相機、畫面更新、估齡或身分匹配。",
        "",
    ]
    for a in DIRECT:
        pool = [k for k in ORDER if meta[k]["mac"] <= 24]
        leaders = [
            max(group, key=lambda k: d["public"][k][a]["hard"])
            for group in (pool, ORDER)
        ]
        counts = sum(
            all(
                d["public"][k][a][l] >= v
                for l, v in [("easy", 0.965), ("medium", 0.955), ("hard", 0.87)]
            )
            for k in pool
        )
        lines.append(
            f"- {ARMS[a]}在 24G 內的最高 Hard 為 {leaders[0]} 的 {100 * d['public'][leaders[0]][a]['hard']:.3f}%，全部模型的最高 Hard 為 {leaders[1]} 的 {100 * d['public'][leaders[1]][a]['hard']:.3f}%（{meta[leaders[1]]['mac']:.4f}G）。24G 內同時達到 96.5 / 95.5 / 87.0 的有 {counts} / {len(pool)} 組。"
        )
        delta = [v["time"][a]["change_pct"] for v in meta.values()]
        lines.append(
            f"- {ARMS[a]}的中位延遲變動 {np.median(delta):+.3f}%，有 {sum(x > 3 for x in delta)} 組慢超過 3%。"
        )
    bound = read("boundary")
    if bound["lock"] != digest(LOCK):
        raise ValueError("Cross-check drift")
    lines += [
        "",
        "## YOLOv7 跨後端複核",
        "",
        "跨家族 B 版在 NVIDIA L4 的 Medium 比 95.5% 目標僅高 0.0012 個百分點，因此另用 Mac 重跑原版及修正版。固定同一批 3,226 張圖，依 61 個事件類別做 4,000 次配對重抽。這是事後的重現檢查，不是新增的獨立盲測。兩個後端的點估計都達到三項精度目標，但原版與修正版均需 51.715G，超過 24G 上限。",
        "",
        "| 難度 | NVIDIA L4 原版 → B | Core ML 原版 → B | Mac 配對增益 pp [95%] | Mac 修正後 AP 95% 區間 |",
        "|---|---:|---:|---:|---:|",
    ]
    for lev, r in bound["results"].items():
        v = d["public"]["y7"]
        ci = r["score_ci95"]
        lines.append(
            f"| {lev.title()} | {v['base'][lev] * 100:.3f} → {v['adapt'][lev] * 100:.3f} | {r['base'] * 100:.3f} → {r['adapt'] * 100:.3f} | {interval(r)} | [{ci[0] * 100:.3f}, {ci[1] * 100:.3f}] |"
        )
    lines += [
        "",
        "Mac 配對增益的三個單項區間均高於零，但三個絕對分數的區間仍跨越目標。因此同模型前後改善的證據，強於對未知事件穩定過線的證據。後端的解碼與 NMS 實作略有不同。[完整重抽結果](boundary.json)",
    ]
    lines += [
        "",
        "## 只靠權重的額外檢驗",
        "",
        "下列兩種規則是在主測進行期間另外提出的探索性方法，以同一批凍結候選重放，沒有把結果當成新的獨立盲測。條件投影求能滿足高分條件的線性參考特徵，無法保證這個特徵可以由影像生成。對已確認 ReLU 輸入的頭，另加非負約束求解。[高分條件](conditional/README.md) · [非負條件與不可行證書](cone/README.md)",
        "",
        "| 方法 | 非零提議 | UFDD | Open Images | FDDB | Make ML |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for label, r in [("原始條件", cond), ("非負重解", cone)]:
        n = sum(bool(np.any(v)) for v in r["conditional_proposals"].values())
        lines.append(
            f"| {label} | {n}/22 | "
            + " | ".join(
                f"{r['panels'][s]['conditional_vs_base']['pp']:+.3f}" for s in SPLITS
            )
            + " |"
        )
    lines += [
        "",
        "固定原版提案和標註配對時，原 IoU 距門檻大於兩個框之間的 Jaccard 距離，就能保證該配對不跨越門檻。下表合計所有權重的配對，會重複包含同一張圖。沒有重做 NMS 或在修改後重新指派真值。這些計數只檢驗幾何界，不能當作最終 AP。[推導、不可辨識反例與驗證範圍](geometry.md)",
        "",
        "| 方法 | 固定配對數 | 0.50 不跨線保證 | 0.50 上升 / 下降 | 0.75 不跨線保證 | 0.75 上升 / 下降 |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for a in DIRECT:

        def total(label, method=a):
            return sum(v[method][label] for s in amb.values() for v in s.values())

        lines.append(
            "| "
            + ARMS[a]
            + f" | {total('pairs'):,} | "
            + " | ".join(
                f"{100 * total('stable_bound_' + l) / total('pairs'):.2f}% | {total('gain_' + l):,} / {total('loss_' + l):,}"
                for l in ["50", "75"]
            )
            + " |"
        )
    lines += [
        "",
        "[主評估](blind.json) · [預先規則](../../experiments/adapt/protocol.json) · [凍結資訊](freeze.json) · [權重先驗](prior/README.md) · [部署延遲](timing.json) · [公開驗證](public.json) · [套件驗證](portable.json)",
    ]
    (OUT / "README.md").write_text("\n".join(lines) + "\n")


if __name__ == "__main__":
    result = dataset()
    export(result)
    findings(result)
