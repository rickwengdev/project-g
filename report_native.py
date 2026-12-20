"""Build the deployment comparison from measured aggregates, never from raw faces."""

import json
from pathlib import Path

DIR = Path(__file__).parent / "reports"


def read(name):
    return json.loads((DIR / (name + ".json")).read_text())


def make():
    det = read("detection")
    det["silicon"] = read("wide_native")
    audit = read("wide_audit")
    people = read("silicon_heldout")
    times = read("silicon_identity_time")
    wide = read("silicon_detection_time")
    replay = read("native_replay")
    systems = {"silicon": "Project G 原生版", "yunet": "OpenCV YuNet", "yolo": "YOLOv8n-face"}
    lines = [
        "# Project G v1.2｜Apple Silicon 實測",
        "",
        "本次比較限於 M1 Pro、CPU 單執行緒、batch 1，以及指定權重和後端。偵測、身分和年齡分開評估。原生版採用 C++、NEON 和 Accelerate，保留既有 SCRFD-500M 與 MobileFaceNet 的模型規模。測試資料沿用歷史版本，適合回歸比較，仍需外部資料驗證泛化能力。",
        "",
        "## 人群中的人臉偵測",
        "",
        "| 偵測器 | AP50 | F1 | 精確率 | 召回率 | 中位毫秒 | P95 毫秒 |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for key, label in systems.items():
        r, t = det[key], wide[key]
        lines.append(
            f"| {label} | {r['ap50']:.2%} | {r['f1']:.2%} | {r['precision']:.2%} | {r['recall']:.2%} | {t['median_ms']:.2f} | {t['p95_ms']:.2f} |"
        )
    control = audit["control_640"]
    delta = audit["yolo"]["native_delta_ci95"]["f1"]
    lines.extend(
        [
            "",
            f"沿用 WIDER FACE 自訂切分，測試 {audit['images']:,} 張圖和 {det['silicon']['valid_faces']:,} 個有效框。IoU ≥ 0.5 一對一配對，忽略僅對應無效標註的候選框。按圖片配對重抽樣 2,000 次，原生版相對 YOLO 的 F1 差值 95% 區間為 {delta[0] * 100:+.2f} 至 {delta[1] * 100:+.2f} 個百分點。",
            "",
            "原生版依長寬比選擇約 66.6 萬像素的輸入，長邊最多 1,440 像素，尺寸取至 32 的倍數。參考模型使用 640×640，約 41 萬像素。原生版消除大面積補邊，得以處理更多有效像素。此表比較各自部署設定。",
            "",
            f"**固定解析度的限制**　用第一版 SCRFD 在相同 640×640 補邊輸入下的快取候選框套用本版校正，AP50 為 {control['ap50']:.2%}、F1 為 {control['f1']:.2%}，均低於 YOLO。這是隔離輸入配置影響的對照，未針對 640 重新訓練。",
            "",
            "645 張校準圖採三折交叉驗證，用定位點、長寬比及相鄰人臉的分布修正框與分數。在校準精確率至少 84% 的候選門檻中選 F1 最高者。第一版對照組各用其校準 F1 最高的門檻。",
            "",
            f"若原生版也直接最大化校準 F1，測試精確率為 {det['silicon']['unconstrained']['precision']:.2%}、召回率 {det['silicon']['unconstrained']['recall']:.2%}、F1 {det['silicon']['unconstrained']['f1']:.2%}。這項對照沒有更動模型。",
            "",
            "## 單人身分辨識與估齡",
            "",
            "| 辨識流程 | Rank-1 | 正確接受率 | 陌生人誤認 | 本人漏檢 | 中位毫秒 | P95 毫秒 |",
            "| --- | ---: | ---: | ---: | ---: | ---: | ---: |",
        ]
    )
    for key, label in systems.items():
        if key == "silicon":
            r = people["identity"]
        else:
            r = people["against"][key]["identity"]
            label += " + SFace"
        t = times[key]
        lines.append(
            f"| {label} | {r['rank1']:.2%} | {r['dir']:.2%} | {r['false_positives']} / {r['unknown_probes']} | {r['missed_known']} | {t['median_ms']:.2f} | {t['p95_ms']:.2f} |"
        )
    a, t = people["age"], times["silicon_age"]
    equal = people["identity_1pct"]
    lines.extend(
        [
            "",
            "AgeDB 測試 113 人，兩輪各登錄 36 人，每人用 3 張參考照。710 次已登錄查詢、410 次陌生人查詢。Rank-1 忽略拒認門檻，正確接受率還要求通過門檻。漏檢算失敗。原生版偵測邊長 256，未找到臉時另試 160。對正反兩個方向取特徵後平均。YuNet 使用 320，YOLO 使用固定 640。YOLO 僅供偵測與定位。",
            "",
            f"原生版在 207 次獨立陌生人校準查詢設定誤認目標為 0.5%，對照組沿用 1%。若全用 1%，原生版正確接受率為 {equal['dir']:.2%}，誤認 {equal['false_positives']} / {equal['unknown_probes']}。誤認事件稀少，無法保證實際名單的誤認率。",
            "",
            f"原生版開啟估齡後的中位延遲為 {t['median_ms']:.2f} 毫秒，P95 為 {t['p95_ms']:.2f} 毫秒。在 {a['n']:,} 張照片上，平均絕對誤差 {a['mae']:.2f} 歲，中位誤差 {a['median_absolute_error']:.2f} 歲。校準範圍為上下 {a['radius']:.2f} 歲，實際覆蓋率 {a['coverage']:.2%}。年齡只能估計外觀，不能據此確認生理年齡或判定是否成年。",
            "",
            f"在 {people['caffe_subset']['n']:,} 張共同照片上，參考 Caffe 年齡分組以組別中點換算後的誤差為 {people['caffe_subset']['mae']:.2f} 歲，原生版為 {people['silicon_subset']['mae']:.2f} 歲。分組和裁切方法不同。與 v1.1 近照版的共同比較為 {people['silicon_mae']:.2f} 對 {people['portrait_mae']:.2f} 歲，兩版接近。",
            "",
            "## 時間與影片迴圈",
            "",
            f"每組暖機 10 張，再以相同 160 張照片交錯跑 3 輪。偵測採用 {wide['common']} 次計時，辨識比較採用所有管線均成功找到主要人臉的 {times['common']} 次。排除磁碟、解碼、相機讀取與顯示。三輪使用相同照片，不能視為三倍獨立樣本。詳細的單輪中位數和 P95 列於 JSON。",
            "",
            "| 720p 模擬雙人畫面 | 正確畫格 | 迴圈 FPS |",
            "| --- | ---: | ---: |",
        ]
    )
    for key, title in [("close", "近距離"), ("crowd", "人群")]:
        for case, label in [("two_known", "兩人已登錄"), ("known_unknown", "一名陌生人")]:
            r = replay[key][case]
            lines.append(
                f"| {title}，{label} | {r['correct_frames']} / {r['frames']} | {r['loop_fps']:.1f} |"
            )
    lines.extend(
        [
            "",
            "由同一批測試照片合成兩人移動畫面，實際執行辨識、年齡輸出、標註與退出流程。相機和顯示視窗以記憶體畫格取代。此項用來檢查功能，無法代表實機攝影、遮擋、運動模糊或跨影格追蹤表現。",
            "",
            "[WIDER 校準](wide_calibration.json) · [測試](wide_native.json) · [配對重抽樣](wide_audit.json) · [偵測計時](silicon_detection_time.json) · [身分與年齡](silicon_heldout.json) · [辨識計時](silicon_identity_time.json) · [畫格驗證](native_replay.json) · [重建說明](../README.md)",
            "",
        ]
    )
    (DIR / "NATIVE.md").write_text("\n".join(lines))


if __name__ == "__main__":
    make()
