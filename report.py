"""Build the short local report directly from measured JSON."""

import json
from pathlib import Path

REPORTS = Path(__file__).parent / "reports"


def read(name):
    return json.loads((REPORTS / (name + ".json")).read_text())


def main():
    h, t = read("heldout"), read("latency")
    identity, age, groups = h["identity"], h["age"], h["age"]["groups"]
    d, td = read("detection"), read("detector_latency")
    train = read("training")
    a, b = identity["project_g"], identity["project_g_fp32"]
    lines = [
        "# Project G｜模型實測",
        "",
        (
            f"快速版在 {a['known_probes']} 次本人查詢中正確接受 {round(a['dir'] * a['known_probes'])} 次，"
            f"在 {a['unknown_probes']} 次陌生人查詢中錯認 {a['false_positives']} 次。"
            f"全精度版正確接受 {round(b['dir'] * b['known_probes'])} 次，錯認 {b['false_positives']} 次。"
            "多人偵測和單人辨識各有不同的速度與準確率取捨。"
        ),
        "",
        "## 身分辨識",
        "",
        (
            "Rank-1 衡量已登錄者在不設拒認門檻時的第一名命中率。正確接受率還要求通過門檻。"
            "陌生人誤認率越低越好。各系統都用獨立校準集設定門檻，測試集上的誤認率可以不同。"
        ),
        "",
        "| 模型 | Rank-1 | 正確接受率 | 陌生人誤認率 | 本人漏檢 | 接受但叫錯名字 |",
        "| --- | ---: | ---: | ---: | ---: | ---: |",
    ]
    systems = [
        ("project_g", "Project G 快速版"),
        ("project_g_fp32", "Project G 全精度版"),
        ("yunet_sface", "OpenCV YuNet + SFace"),
        ("yolo_sface", "YOLOv8n-face + SFace"),
        ("yunet_lbph", "YuNet + LBPH"),
        ("raw_mobilefacenet", "快速版未加訓練層"),
        ("raw_mobilefacenet_fp32", "全精度版未加訓練層"),
    ]
    for key, label in systems:
        r = identity[key]
        lines.append(
            f"| {label} | {r['rank1']:.2%} | {r['dir']:.2%} | {r['fpir']:.2%} | {r['missed_known']} | {r['wrong_name_when_known']} |"
        )
    lines.extend(
        [
            "",
            (
                f"新增訓練層使用 {train['identity']['positive_pairs']:,} 組同人及 {train['identity']['negative_pairs']:,} 組異人配對。"
                "下表按已登錄者分組，配對重抽樣 2,000 次。差值以百分點表示，固定已校準門檻。"
                "區間未涵蓋校準門檻及預訓練資料的不確定性。"
            ),
            "",
            "| 快速版相較於 | 正確接受率差值 | 95% 區間 |",
            "| --- | ---: | ---: |",
        ]
    )
    for key, label in systems[2:4] + systems[5:6]:
        r = h["paired_rank1_dir"][key]
        lo, hi = r["ci95"][1]
        lines.append(f"| {label} | {r['delta'][1] * 100:+.2f} | {lo * 100:+.2f} 至 {hi * 100:+.2f} |")
    lines.extend(
        [
            "",
            "## 單人處理時間",
            "",
            (
                f"毫秒數越低越好。中位數使用所有系統都偵測成功的 {t['common_detections']} 張，"
                f"P95 使用完整 {t['n']} 張。包含找臉、對齊、特徵提取與 36 人名單比對。攝影機幀率未實測。"
            ),
            "",
            "| 流程 | 共同樣本中位毫秒 | 全體 P95 毫秒 | 有偵測到臉 |",
            "| --- | ---: | ---: | ---: |",
        ]
    )
    for key, label in [
        ("project_g", "快速版辨識"),
        ("project_g_age", "快速版辨識與年齡"),
        ("project_g_fp32", "全精度版辨識"),
        ("project_g_fp32_age", "全精度版辨識與年齡"),
        ("yunet", "YuNet + SFace"),
        ("yolo", "YOLOv8n-face + SFace"),
    ]:
        r = t[key]
        lines.append(f"| {label} | {r['median_common_ms']:.2f} | {r['p95_ms']:.2f} | {r['detected']} |")
    lines.extend(
        [
            "",
            "## 外觀年齡",
            "",
            (
                f"快速版在 {age['images']:,} 張獨立照片中取得 {age['project_g']['n']:,} 個估計，"
                f"絕對誤差中位數 {age['project_g']['median_absolute_error']:.2f} 歲。"
                f"校準所得範圍為估計值上下 {age['project_g']['radius']:.2f} 歲。"
                "偏差為預測減去標示年齡。年輕和高齡樣本的誤差都較大，尤其未滿 18 歲樣本數很少。"
            ),
            "",
            "| 年齡組 | 張數 | 平均絕對誤差（歲） | 平均偏差（歲） | 範圍覆蓋率 |",
            "| --- | ---: | ---: | ---: | ---: |",
        ]
    )
    for label, r in [
        ("快速版全部", age["project_g"]),
        *groups.items(),
        ("全精度版全部", age["project_g_fp32"]),
    ]:
        lines.append(f"| {label} | {r['n']} | {r['mae']:.2f} | {r['bias']:+.2f} | {r['coverage']:.2%} |")
    lines.extend(
        [
            "",
            (
                f"同一批可用照片上，原始年齡分支的平均絕對誤差為 {age['original']['mae']:.2f} 歲。"
                f"另取 {age['caffe_subset']['n']:,} 張共同樣本，第一個參考專案的 Caffe 分類器以分組中點換算後誤差為 "
                f"{age['caffe_subset']['mae']:.2f} 歲，快速版為 {age['project_g_subset']['mae']:.2f} 歲。"
                "Caffe 使用原版 SCRFD 框加 20 像素邊界。分組中點換算及不同裁切都會影響數值。"
            ),
            "",
            "## 多人偵測",
            "",
            (
                f"WIDER FACE 自訂切分共驗收 {d['test_images']:,} 張、{d['int8']['valid_faces']:,} 個有效框。"
                "AP50 彙整不同門檻下的精確率與召回率。F1 代表校準門檻的表現。"
                f"時間另取 {td['n']} 張依隨機順序交錯重測，不含身分比對與年齡。"
            ),
            "",
            "| 偵測器 | 輸入邊長 | AP50 | F1 | 精確率 | 召回率 | 中位毫秒 |",
            "| --- | ---: | ---: | ---: | ---: | ---: | ---: |",
        ]
    )
    for key, label, size in [
        ("int8", "SCRFD 量化", 640),
        ("scrfd", "SCRFD 全精度", 640),
        ("yunet", "OpenCV YuNet", 640),
        ("yolo", "YOLOv8n-face", 640),
        ("crowd", "Project G 人群模式", "320 + 1024"),
    ]:
        r = d[key]
        lines.append(
            f"| {label} | {size} | {r['ap50']:.2%} | {r['f1']:.2%} | {r['precision']:.2%} | {r['recall']:.2%} | {td[key]['median_ms']:.2f} |"
        )
    lines.extend(
        [
            "",
            (
                "人群模式對同一張圖執行兩次量化偵測，合併不同尺寸的結果。它有較高的運算成本。"
                "對照組只代表本次指定的權重與後端。完整設定、資料限制及重跑步驟見 [使用說明](../README.md)。"
            ),
            "",
        ]
    )
    (REPORTS / "RESULTS.md").write_text("\n".join(lines))


if __name__ == "__main__":
    main()
