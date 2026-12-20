"""Build the comparison directly from the aggregate results."""

import json

from .assets import OUT


def read(name):
    return json.loads((OUT / f"{name}.json").read_text())


def render():
    t = read("timing")
    read("large_pair")
    comp = read("bootstrap")
    identity = read("identity")
    age = read("age")["models"]
    fusion = read("age_fusion")
    fit = read("age_fusion_fit")
    flows = identity["targets"]["0.005"]
    flows["cascade_single"]
    lines = [
        "# Project G｜強基準與精度模式",
        "",
        "本輪沿用公開模型權重，主要改進是調度、融合和評測。主線的輕量模型仍可用。實驗不構成官方榜單提交，也未證明所有辨識領域領先。",
        "",
        "## 1　WIDER FACE 驗證集",
        "",
        "本機以完整 3,226 張驗證圖重現公開分組評分，Easy、Medium、Hard 各有 7,211、13,319、31,958 個有效目標。分組可重疊。AP 越高越好。延遲為同批 96 張已解碼影像的中位數，含整個偵測流程及融合，排除載入與編譯。",
        "",
        "| 偵測模型 | 輸入邊長 | Easy | Medium | Hard | 中位毫秒 |",
        "| --- | --- | ---: | ---: | ---: | ---: |",
    ]
    for key, label, size in [
        ("yunet", "OpenCV YuNet", "640"),
        ("yolo", "YOLOv8n-face", "640"),
        ("scrfd05_640", "SCRFD-500M", "640"),
        ("edge", "500M 原生自適應，無校正", "約 66.6 萬像素"),
        ("scrfd25_640", "SCRFD-2.5G", "640"),
        ("scrfd10_640", "SCRFD-10G", "640"),
        ("scrfd34_640", "SCRFD-34G", "640"),
        ("retina50_640", "RetinaFace-R50", "640"),
        ("scrfd10_1280", "SCRFD-10G", "1280"),
        ("scrfd05_1920", "SCRFD-500M", "1920"),
        ("two_scales", "10G 雙尺寸", "640 + 1280"),
        ("precision", "10G 雙尺寸 + 500M", "640 + 1280 + 1920"),
        ("equal_size", "10G、34G 與 RetinaFace", "640 × 3 次"),
        ("large_pair", "**精度模式，34G + 10G**", "640 + 1280"),
        ("ensemble", "五路融合", "三種尺寸"),
    ]:
        a = read(key)
        ms = f"{t['detection'][key]['p50_ms']:.2f}" if key in t["detection"] else "—"
        lines.append(
            f"| {label} | {size} | {a['easy']:.2%} | {a['medium']:.2%} | {a['hard']:.2%} | {ms} |"
        )
    d = comp["scrfd34_640"]["hard"]
    k = comp["scrfd10_1280"]["hard"]
    lines.extend(
        [
            "",
            f"精度模式在 Hard 比 34G / 640 高 {d['delta_pp']:.2f} 個百分點，95% 區間 {d['ci95_pp'][0]:+.2f} 至 {d['ci95_pp'][1]:+.2f}。比同為 1,280 輸入的單次 10G 高 {k['delta_pp']:.2f} 點，區間 {k['ci95_pp'][0]:+.2f} 至 {k['ci95_pp'][1]:+.2f}。雙路多做一次推論，不能據此主張相同算力下領先。按 61 個事件類別成組重抽 2,000 次，固定全圖的分數正規化，未做多重比較校正。",
            "",
            "分數來自 [WIDER 公開評估程式](https://github.com/biubug6/Pytorch_Retinaface/blob/master/widerface_evaluate/evaluation.py)規則的本機重寫。使用官方驗證分組索引、含端點的 IoU、0.5 配對、各圖最高 IoU 目標、忽略框、全域分數正規化與 1,000 個門檻的精確率包絡。模型以 0.05 預篩、0.4 NMS、最多 750 個輸出框比較。舊版 wide.npz 曾用 645 張驗證圖調整，本表全數排除該校正器。舊模型使用原始快取，前輪用過其中部分圖片來選像素預算，不能當成新盲測。",
            "",
            "多路融合先做抑制，將候選框分配給 IoU 至少 0.45 的最接近保留框，以分數平方加權位置，並按其他推論路徑的一致性修正分數。雙路方案由本輪探索後選定。五路方案的 Easy 與 Medium 略高，Hard 及速度較差。獨立核對時曾發現 RetinaFace 先驗框尺寸錯誤，已依 [權重說明](https://huggingface.co/nakamura196/retinaface-r50-onnx)重算其全部輸出及相依的融合版本。",
            "",
            "## 2　AgeDB 開放名單辨識",
            "",
            "沿用人物隔離的 113 名測試者、兩輪 36 人名單、每人三張登錄照。每種方法用同一組定位與裁切，另用 207 次陌生人校準查詢將誤認目標設為 0.5%。Rank-1 忽略拒認門檻，正確接受率同時要求通過門檻及身分正確。這裡是 1:N 辨識，不是 1:1 TAR。",
            "",
            "| 辨識方式 | Rank-1 | 正確接受 / 710 | 陌生人誤認 / 410 | 已登錄中位 ms | 陌生人中位 ms | 混合平均 ms |",
            "| --- | ---: | ---: | ---: | ---: | ---: | ---: |",
        ]
    )
    for key, label in [
        ("mbf_raw", "MobileFaceNet 單次"),
        ("mbf_flip", "MobileFaceNet 加鏡像"),
        ("native", "v1.2 原生訓練層"),
        ("r50_raw", "R50"),
        ("r50_flip", "R50 加鏡像"),
        ("r100_raw", "R100"),
        ("r100_flip", "R100 加鏡像"),
        ("always_fused", "每次融合 R100 加鏡像"),
        ("cascade", "條件融合，加鏡像"),
        ("cascade_single", "**條件融合，R100 單次**"),
        ("r50_r100", "R50 + R100 加鏡像"),
        ("three_way", "三路融合"),
    ]:
        r = flows[key]
        record = t["identity"].get(key)
        times = (
            "— | — | —"
            if record is None
            else f"{record['known']['p50_ms']:.2f} | {record['unknown']['p50_ms']:.2f} | {record['all']['mean_ms']:.2f}"
        )
        lines.append(
            f"| {label} | {r['rank1']:.2%} | {round(710 * r['dir'])}（{r['dir']:.2%}） | {r['false_positives']} | {times} |"
        )
    lines.extend(
        [
            "",
            "同骨幹、同鏡像下，v1.2 訓練層較原始餘弦比對多接受 10 次，Rank-1 不變。條件融合較 v1.2 多接受 14 次。與 R100 單獨比對時，身分命中和正確接受率持平。410 次陌生人查詢有重複人物，零次誤認不能保證部署零風險。",
            "",
            f"原生分數低於 0.45 或前兩名差距低於 0.15 時才呼叫 R100，以 0.25 原生加 0.75 R100 計分。已登錄查詢有 {identity['fallback_known']:.2%} 進入複核，陌生人有 {identity['fallback_unknown']:.2%}。初版使用 R100 鏡像，看到對照後才加測單次版並採用它。啟用時須重新登錄獨立名單。時間使用 96 次本人與 48 次陌生人交錯量測，混合平均依人群比例改變。未計首次載入模型的等待時間。",
            "",
            "## 3　LFW 1:1 配對",
            "",
            "使用原始 6,000 對、7,701 張相片與指定十折。每折以其餘九折挑選正確率門檻，另以其餘折的負對設定 0.1% FAR 目標。這一項使用單張特徵餘弦，沒有啟用開放名單複核。",
            "",
            "| 特徵 | 十折平均正確率 | 誤接 / 誤拒 | 實測 FAR | TAR |",
            "| --- | ---: | ---: | ---: | ---: |",
        ]
    )
    for key, r in read("lfw").items():
        f = r["far_0.001"]
        lines.append(
            f"| {key} | {r['accuracy']:.3%} | {r['fp']} / {r['fn']} | {f['observed_far']:.3%} | {f['tar']:.3%} |"
        )
    lines.extend(
        [
            "",
            "mbf_r100 為單張 R100 與鏡像 MobileFaceNet 的分數加權。R50 和 R100 取自 [InsightFace buffalo_l 和 antelopev2](https://github.com/deepinsight/insightface/blob/master/model_zoo/README.md)。預訓練資料可能含有同名人物。這裡沒有 IJB-C 測試，[NIST 已停止發放 IJB 系列](https://www.nist.gov/programs-projects/face-challenges)。",
            "",
            "## 4　外觀年齡",
            "",
            "| 方法 | 平均絕對誤差（歲） | 5 歲內 | 70 歲以上誤差 | 中位 ms |",
            "| --- | ---: | ---: | ---: | ---: |",
        ]
    )
    for r, label, key in [
        (age["native"], "v1.2", "native"),
        (age["moments"], "新增空間變異與人物內損失", None),
        (age["mivolo_v2_face_only"], "MiVOLO v2 只用臉", "mivolo"),
        (fusion, "**雙模型估齡**", "fusion"),
    ]:
        ms = f"{t['age'][key]['p50_ms']:.2f}" if key else "—"
        lines.append(
            f"| {label} | {r['mae']:.3f} | {r['within_5']:.2%} | {r['groups']['70']['mae']:.2f} | {ms} |"
        )
    delta = fusion["minus_mivolo"]
    lines.extend(
        [
            "",
            f"同一套人物隔離切分的 3,287 張、113 人。融合比 MiVOLO 少 {abs(delta['delta'][0]):.3f} 歲，按人物重抽樣的 95% 差值區間為 {delta['ci95'][0][0]:+.3f} 至 {delta['ci95'][0][1]:+.3f} 歲。70 歲以上仍以原生版較準。融合誤差範圍約正負 {fusion['radius']:.2f} 歲，覆蓋率 {fusion['coverage']:.2%}。估計不可作為年齡核驗或健康依據。",
            "",
            f"權重來自 {fit['tune_n']} 張非測試照片，另外 {fit['cal_n']} 張用於誤差範圍。公式為 {fit['w']:.0%} MiVOLO 加 {1 - fit['w']:.0%} 原生估計，再加 {fit['bias']:.3f} 歲。這是看到首輪估齡結果後追加的探索。依 [MiVOLO v2 匯出說明](https://huggingface.co/Sam-Apostel/mivolo-v2-age-onnx)使用臉部裁切及正規化黑色身體圖。時間用 48 張測量，包含定位與估齡，不含名單比對。",
            "",
            "文獻提供量級參考。[MiVOLO 原論文表 4](https://arxiv.org/pdf/2307.04616#page=10)的 D1 臉部版報告 5.55 歲，[Paplhám 與 Franc 的 AgeDB 實驗](https://arxiv.org/pdf/2307.04570#page=8)中 FaRL + MLP 為 5.64 歲。權重、訓練與測試切分、臉部裁切不一致，不能用這些數字排列名次。",
            "",
            "## 5　CVRM 改用分類標籤驗證",
            "",
            "另選十個前兩輪未使用的 UCR 資料集，沿用來源切分，五個種子。每次只用訓練集三折的折外預測學習整組資料共用的模型權重。以 0.1 為間距搜尋非負、和為 1 的組合，使 one-hot 分類平方誤差最小。特徵與讀出在每折重擬。DiatomSizeReduction 有一類只有一筆訓練樣本，該筆只用於每折訓練，從折外選權評分排除。",
            "",
        ]
    )
    series = read("series")
    for name, value in series["macro"].items():
        lines.append(f"- {name}　{value:.2%}")
    p = series["primary"]
    lines.extend(
        [
            "",
            f"與第三路改用同種子原始訊號的對照相比，CVRM 殘差方案平均差 {p['mean_pp']:+.3f} 個百分點，95% 區間 {p['ci95_pp'][0]:+.3f} 至 {p['ci95_pp'][1]:+.3f}，符號檢定 p = {p['sign_p']:.3f}。未顯示穩定增益。單純平均 MiniRocket 和 MultiRocket 的均值最高。這次的分類後融合並非重新訓練 CVRM 神經骨幹，十份資料不可與上輪的十五份混算。",
            "",
            "## 評估範圍",
            "",
            "M1 Pro，batch 1。強對照採 ONNX Runtime Core ML ALL，允許 CPU 回退。近照定位及 MobileFaceNet 使用原生 CPU，舊對照讀取 CPU 快取。計時排除影像解碼、首次編譯及顯示，暖機六次。偵測模型按組順序計時，身分和年齡交錯計時。並非所有設備或所有演算法的公平速度排名。未測隱藏測試集，沒有全球 SOTA 聲明。",
            "",
            "[重現與來源](../../experiments/frontier/README.md) · [時間](timing.json) · [配對重抽樣](bootstrap.json) · [辨識](identity.json) · [驗證](lfw.json) · [年齡](age_fusion.json) · [分類](series.json)",
            "",
        ]
    )
    (OUT / "README.md").write_text("\n".join(lines))


if __name__ == "__main__":
    render()
