"""Render local 640 single-pass public/development results. Never read the new blind panels."""

import json

from .audit import OUT, digest
from .fetch import SPEC
from .public import APIS, raw_file
from .public import read as cache

NAMES = {
    "yv2": "YOLO-FaceV2",
    "m6s": "Meituan YOLOv6-S",
    "m6n": "Meituan YOLOv6-N",
    "ys05": "Yakhyo SCRFD-500M",
    "ys25": "Yakhyo SCRFD-2.5G",
    "ys10": "Yakhyo SCRFD-10G",
    "d10s": "YOLOv10s",
    "d10n": "YOLOv10n",
    "d10m": "YOLOv10m",
    "kface": "kc12700 YOLOv12n",
    "y7tiny": "YOLOv7-tiny",
    "y7lite": "YOLOv7-lite-s",
    "d6n": "deepghs YOLOv6n",
    "d8n": "deepghs YOLOv8n",
    "pose11n": "YOLO11n-pose",
    "scrfd10gn": "SCRFD-10G GN",
    "a11n": "AdamCodd YOLOv11n",
    "r025": "RetinaFace-M0.25",
    "metrM": "Metrika Medium",
    "metrS": "Metrika Small",
    "metrT": "Metrika Tiny",
}
DIFF = ("easy", "medium", "hard")


def load(stem):
    return json.loads((OUT / (stem + ".json")).read_text())


def triple(values):
    return " / ".join(f"{100 * values[k]:.3f}" for k in DIFF)


def paired(values):
    return " | ".join(
        f"{values[k]['pp']:+.3f} [{values[k]['ci95_pp'][0]:+.3f}, {values[k]['ci95_pp'][1]:+.3f}]"
        for k in DIFF
    )


def run():
    inventory = load("inventory")
    uncertainty = load("public_checks")
    assert set(inventory) == set(SPEC)
    for k, record in inventory.items():
        assert record["info"]["sha256"] == SPEC[k]["sha256"]
    lines = [
        "# 24G 單次 640 人臉偵測器初篩",
        "",
        "**重要限制**　YOLO-FaceV2 的公開原始權重在本機 WIDER 驗證集上跨過三個點估計門檻，但來源庫同時含有和全體 train + val 圖片數相符的另一份設定。這份權重是否使用該設定尚未確定。公開表只能證明工程可重現性，不能證明獨立泛化、算子貢獻或官方 SOTA。請先看[權重來源、資料分割與授權核查](provenance.md)。",
        "",
        "## 公開驗證",
        "",
        "3,226 張 WIDER FACE 公開驗證圖，按官方難度矩陣分 Easy / Medium / Hard。兩個模型均為外部原版，單骨幹、640 × 640 等比例縮放置中補邊，每圖一次前向，Core ML ALL 加 CPU fallback，ONNX Runtime 1.32.0。三元組順序均為 Easy / Medium / Hard，單位為百分比。",
        "",
        "| 原模型 | 提案下限 | AP50 | AP75 | NMS 前 / 後框數 | Hard TP / FP（0.5） |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for k in ["yv2", "m6s"]:
        r = load(k + "_public")
        assert r["model_sha256"] == APIS[k].SHA[k] == SPEC[k]["sha256"]
        assert r["raw_sha256"] == digest(raw_file(k))
        assert len(cache(k)) == r["images"] == 3226
        for view in ["nominal", "exploratory"]:
            b = r[view]
            reference = uncertainty["scores"][k if view == "nominal" else k + "_005"]
            assert all(
                abs(b["AP50"][lev] - reference[lev]["ap50"]) < 1e-9 for lev in DIFF
            )
            display = b["display"]["hard"]
            cut = "0.05 主測" if view == "nominal" else "0.005 探索"
            lines.append(
                f"| [{NAMES[k]}]({k}_public.json) | {cut} | {triple(b['AP50'])} | {triple(b['AP75'])} | {b['uncapped']:,} / {b['post_nms']:,} | {display['tp50']:,} / {display['fp50']:,} |"
            )
    lines.extend(
        [
            "",
            "主測為分數大於 0.05，前處理和低門檻探索均保留 NMS 前 5,000 與 NMS 後 750 個上限，貪婪 NMS IoU 0.4。兩個門檻都使用同一份原始網路輸出，沒有再跑網路。0.005 僅為額外敏感度分析。前欄 NMS 前框數為逐圖取前 5,000 之前的全體提案。",
            "0.05 與 0.005 的 AP 差異同時受到候選覆蓋和 1,000 點分箱影響，顯示門檻固定為 0.5。圖內少於 48 個提案時，低門檻另走相同 IoU 的 OpenCV NMS，避免既有函式在此路徑硬篩成 0.05。",
            "",
            "### 事件配對與交叉驗算",
            "",
            "使用本機 1,000 個門檻和含端點 IoU，並以獨立全域排序程式複驗四組 AP50 至絕對誤差 1e-9。正負例和命中數一致。以 61 個事件類別重抽 4,000 次，保留原分數正規化。以下為原版 YOLO-FaceV2 在 0.05 減同裝置對照的百分點差值及單項 95% 區間。除兩款本次原版外，歷史對照僅載入已釘選的公開驗證預測，不重跑舊權重。此表為探索分析，無法排除原模型訓練資料重疊或選模效應。",
            "",
            "| 對照 | Easy | Medium | Hard |",
            "|---|---:|---:|---:|",
        ]
    )
    for k in ["m6s", "y5p+geom_temp", "y7", "y7+adaptive", "yv2_005"]:
        lines.append("| " + k + " | " + paired(uncertainty["yv2_minus_pp"][k]) + " |")
    a, b = uncertainty["scores"]["yv2"]["hard"]["ci95"]
    lines.extend(
        [
            "",
            f"原版 YOLO-FaceV2 主測 Hard 的 95% 區間為 [{100 * a:.3f}, {100 * b:.3f}]，仍跨過 87.0 目標。來源歷史快取、事件種子與全部區間見[配對驗收](public_checks.json)。",
            "",
            "## 開發資料初篩",
            "",
            "本段僅使用既有 WIDER train 的 1,024 張 dev 留出。整體 AP50 只取有效框。h≥50、25、10 依原圖標註框高度分組，不對應官方 Easy、Medium、Hard。這組 WIDER 訓練圖可能在外部預訓練中使用過，不能據此推論測試集精度。",
            "",
            "| 原模型 | 卷積 G MAC | 全體 AP50 | h≥50 | h≥25 | h≥10 | 全體 AP75 |",
            "|---|---:|---:|---:|---:|---:|---:|",
        ]
    )
    for n in (1024, 128):
        if n == 128:
            lines.extend(
                [
                    "",
                    "以下 21 組是上述 dev 名單的前 128 張，包括一個 24G 以上的 29.42G 對照。前 128 張比完整 1,024 張更難，數字不可跨表比較。",
                    "",
                    *lines[
                        lines.index(
                            "| 原模型 | 卷積 G MAC | 全體 AP50 | h≥50 | h≥25 | h≥10 | 全體 AP75 |"
                        ) :
                    ][:2],
                ]
            )
        group = list(OUT.glob(f"*_{n}_coreml.json"))
        assert len(group) == (3 if n == 1024 else 21)
        for p in sorted(group, key=lambda p: -load(p.stem)["AP50"]["overall"]):
            v = load(p.stem)
            k = v["checkpoint"]
            assert v["sha256"] == SPEC[k]["sha256"]
            assert v["images"] == n
            mac = inventory[k]["mac"]["conv_mac"] / 1.0e9
            scores = [
                v["AP50"][x] for x in ["overall", "height50", "height25", "height10"]
            ] + [v["AP75"]]
            lines.append(
                f"| [{NAMES[k]}]({p.name}) | {mac:.4f} | "
                + " | ".join(f"{100 * x:.3f}" for x in scores)
                + " |"
            )
    lines.extend(
        [
            "",
            "在 1,024 張完整 dev 上，最好的新候選 YOLO-FaceV2 的全體 AP50 是 78.835%，低於[既有原始 YOLOv5m 的 81.375%](../../budget/yolo/deployed.json)。這和公開驗證排名不同。由於標註遮罩、樣本和可能的預訓練覆蓋都有差異，這項反轉既不能證實也不能排除訓練資料混用。",
            "",
            "## 規格、去重與取得方式",
            "",
            "篩選調查 27 份公開 ONNX，核對檔案雜湊及真實執行形狀。20 份在 24G 內並完成初篩，一份 29.42G 的 YOLOv10m 額外測量。另三份計算量太高，其中 Meituan YOLOv6-M 為 34.942G、YOLOv8m 為 39.341G、YOLO26l 為 43.044G。這裡的卷積量不含矩陣乘法、解碼、非線性與 NMS。",
            "",
            "三份有重匯出疑慮未用作新模型。scrfd10k 和 yun26 的卷積核與上一輪對照逐項相同。d11s 有 54 / 88 個卷積核摘要完全相同，其餘權重以相同名稱對齊後，88 組卷積核最大差為 1.1921e-7，保守排除。這不證明所有其他預訓練過程互相獨立。[精確數值比對](reexports.json) · [圖與算量清單](inventory.json) · [釘選來源與檔案雜湊](../../../experiments/selective/frontier/assets.json)",
            "",
            "YOLO-FaceV2 有 98 個卷積及六個矩陣乘法，10,368,259,840 卷積 MAC 和 10,752 MatMul MAC。步幅為 4、8、16，原始錨框共 100,800 個。Meituan YOLOv6-S 的 16,069,171,200 MAC 已包含兩個 2 × 2、步幅 2、無重疊的上採樣轉置卷積，共 52,428,800 MAC。YOLOv10 的三個匯出在圖內限制 300 個候選，不等同稠密輸出。",
            "",
            "置中補邊沿用本專案對照。RGB / 255 的 YOLO 用像素值 114，SCRFD 使用原始像素黑邊、RGB 減 127.5 除 128，RetinaFace 使用 BGR 減均值，YuNet 類模型使用 BGR。Yakhyo 原生腳本的補邊位置與此不同。Metrika 原卡使用別的資料及標註條件，且其單圖示例會直接改變長寬比；這裡統一等比例，因此初篩不是對原卡的重現。各分支只比較偵測框。",
            "",
            "### 外部參照與限制",
            "",
            "- [YOLO-FaceV2 原論文](https://arxiv.org/abs/2208.02019)討論 P2、尺度及遮擋。此處已[驗證檢查點來源](provenance.md)，保留 WIDER 訓練混用疑慮。沒有將來源報表轉錄為實測成績。",
            "- [Meituan YOLOv6-face 原作者說明](https://github.com/meituan/YOLOv6/tree/yolov6-face)和[0.3.1 原始發行](https://github.com/meituan/YOLOv6/releases/tag/0.3.1)提供 N、S、M 等 ONNX。[原始頭定義](https://github.com/meituan/YOLOv6/blob/yolov6-face/yolov6/models/effidehead.py#L98-L141)顯示 N/S 以邊距回歸，輸出單一前景分數。原碼庫標示 GPL-3.0。",
            "- [derronqi YOLOv7-face](https://github.com/derronqi/yolov7-face) 的公開系列從 16.8 GFLOPs 直接跳至 103.4 GFLOPs。其 640 表和本機 24G 卷積乘加定義不同。另取得[轉檔者](https://github.com/clibdev/yolov7-face)的 tiny 和 lite-s。",
            "- [SCRFD 論文](https://arxiv.org/abs/2105.04714)特別區分不同解析度和運算分配。新取得的 [Yakhyo SCRFD](https://github.com/yakhyo/scrfd-pytorch) 為另行訓練，作者提供的 640 單尺度 10G Hard 為 83.24%。其程式碼標示 MIT，訓練資料受 WIDER 非商業研究條件限制。",
            "- [deepghs 的 YOLO 集合](https://huggingface.co/deepghs/yolo-face)引用 [akanametov](https://github.com/akanametov/yolo-face)。模型卡、原 repo 及匯出 metadata 各有不同授權描述，這裡僅做本地研究。其 COCO 風格 AP 不能直接當成 WIDER 三難度。另參見[原始 YOLOv10 輸出](https://github.com/ultralytics/ultralytics/blob/v8.3.67/ultralytics/nn/modules/head.py#L132-L156)、[RetinaFace-M0.25 鏡像](https://huggingface.co/tysirai/RetinaFace-MobileNet0.25-ONNX)、[Metrika 模型來源](https://huggingface.co/metrika-labs/FaceDetector-medium)。",
            "- 各卡片和 repo 的授權標示不等於已釐清模型再散布或商用權限。報告與程式未附權重、訓練資料或逐圖輸出。",
            "",
            "[轉換器、原始候選格式、重現命令及失敗紀錄](../../../experiments/selective/frontier/README.md)",
        ]
    )
    (OUT / "README.md").write_text("\n".join(lines) + "\n")


if __name__ == "__main__":
    run()
