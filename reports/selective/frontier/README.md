# 24G 單次 640 人臉偵測器初篩

**重要限制**　YOLO-FaceV2 的公開原始權重在本機 WIDER 驗證集上跨過三個點估計門檻，但來源庫同時含有和全體 train + val 圖片數相符的另一份設定。這份權重是否使用該設定尚未確定。公開表只能證明工程可重現性，不能證明獨立泛化、算子貢獻或官方 SOTA。請先看[權重來源、資料分割與授權核查](provenance.md)。

## 公開驗證

3,226 張 WIDER FACE 公開驗證圖，按官方難度矩陣分 Easy / Medium / Hard。兩個模型均為外部原版，單骨幹、640 × 640 等比例縮放置中補邊，每圖一次前向，Core ML ALL 加 CPU fallback，ONNX Runtime 1.32.0。三元組順序均為 Easy / Medium / Hard，單位為百分比。

| 原模型 | 提案下限 | AP50 | AP75 | NMS 前 / 後框數 | Hard TP / FP（0.5） |
|---|---:|---:|---:|---:|---:|
| [YOLO-FaceV2](yv2_public.json) | 0.05 主測 | 98.231 / 96.932 / 89.116 | 81.516 / 77.230 / 53.382 | 995,015 / 48,241 | 24,905 / 1,121 |
| [YOLO-FaceV2](yv2_public.json) | 0.005 探索 | 98.276 / 97.081 / 90.142 | 81.525 / 77.243 / 53.458 | 1,941,200 / 98,705 | 24,905 / 1,121 |
| [Meituan YOLOv6-S](m6s_public.json) | 0.05 主測 | 96.185 / 94.600 / 85.042 | 78.110 / 74.232 / 49.644 | 735,057 / 223,301 | 22,817 / 1,371 |
| [Meituan YOLOv6-S](m6s_public.json) | 0.005 探索 | 96.197 / 94.622 / 85.088 | 78.101 / 74.227 / 49.644 | 6,109,811 / 1,679,777 | 22,817 / 1,371 |

主測為分數大於 0.05，前處理和低門檻探索均保留 NMS 前 5,000 與 NMS 後 750 個上限，貪婪 NMS IoU 0.4。兩個門檻都使用同一份原始網路輸出，沒有再跑網路。0.005 僅為額外敏感度分析。前欄 NMS 前框數為逐圖取前 5,000 之前的全體提案。
0.05 與 0.005 的 AP 差異同時受到候選覆蓋和 1,000 點分箱影響，顯示門檻固定為 0.5。圖內少於 48 個提案時，低門檻另走相同 IoU 的 OpenCV NMS，避免既有函式在此路徑硬篩成 0.05。

### 事件配對與交叉驗算

使用本機 1,000 個門檻和含端點 IoU，並以獨立全域排序程式複驗四組 AP50 至絕對誤差 1e-9。正負例和命中數一致。以 61 個事件類別重抽 4,000 次，保留原分數正規化。以下為原版 YOLO-FaceV2 在 0.05 減同裝置對照的百分點差值及單項 95% 區間。除兩款本次原版外，歷史對照僅載入已釘選的公開驗證預測，不重跑舊權重。此表為探索分析，無法排除原模型訓練資料重疊或選模效應。

| 對照 | Easy | Medium | Hard |
|---|---:|---:|---:|
| m6s | +2.045 [+1.341, +2.767] | +2.333 [+1.590, +3.093] | +4.074 [+3.145, +4.821] |
| y5p+geom_temp | +2.686 [+1.854, +3.480] | +2.906 [+2.100, +3.654] | +2.543 [+1.908, +3.165] |
| y7 | +1.335 [+0.862, +1.779] | +1.436 [+0.961, +1.869] | +1.170 [+0.591, +1.750] |
| y7+adaptive | +1.301 [+0.827, +1.738] | +1.387 [+0.932, +1.797] | +0.905 [+0.286, +1.521] |
| yv2_005 | -0.045 [-0.088, -0.022] | -0.148 [-0.194, -0.114] | -1.026 [-1.127, -0.869] |

原版 YOLO-FaceV2 主測 Hard 的 95% 區間為 [86.848, 92.155]，仍跨過 87.0 目標。來源歷史快取、事件種子與全部區間見[配對驗收](public_checks.json)。

## 開發資料初篩

本段僅使用既有 WIDER train 的 1,024 張 dev 留出。整體 AP50 只取有效框。h≥50、25、10 依原圖標註框高度分組，不對應官方 Easy、Medium、Hard。這組 WIDER 訓練圖可能在外部預訓練中使用過，不能據此推論測試集精度。

| 原模型 | 卷積 G MAC | 全體 AP50 | h≥50 | h≥25 | h≥10 | 全體 AP75 |
|---|---:|---:|---:|---:|---:|---:|
| [YOLO-FaceV2](yv2_1024_coreml.json) | 10.3683 | 78.835 | 98.468 | 97.172 | 88.971 | 46.640 |
| [Meituan YOLOv6-S](m6s_1024_coreml.json) | 16.0692 | 77.533 | 98.494 | 96.513 | 86.593 | 46.737 |
| [Yakhyo SCRFD-10G](ys10_1024_coreml.json) | 13.3407 | 74.140 | 97.852 | 96.557 | 84.284 | 46.629 |

以下 21 組是上述 dev 名單的前 128 張，包括一個 24G 以上的 29.42G 對照。前 128 張比完整 1,024 張更難，數字不可跨表比較。

| 原模型 | 卷積 G MAC | 全體 AP50 | h≥50 | h≥25 | h≥10 | 全體 AP75 |
|---|---:|---:|---:|---:|---:|---:|
| [YOLO-FaceV2](yv2_128_coreml.json) | 10.3683 | 73.889 | 97.742 | 96.493 | 91.925 | 39.123 |
| [Meituan YOLOv6-S](m6s_128_coreml.json) | 16.0692 | 72.137 | 98.536 | 96.749 | 88.616 | 38.678 |
| [YOLOv7-tiny](y7tiny_128_coreml.json) | 6.5751 | 70.760 | 98.322 | 96.416 | 87.795 | 33.190 |
| [Yakhyo SCRFD-10G](ys10_128_coreml.json) | 13.3407 | 70.499 | 97.899 | 96.727 | 88.005 | 37.997 |
| [SCRFD-10G GN](scrfd10gn_128_coreml.json) | 12.8568 | 68.425 | 98.299 | 96.834 | 85.462 | 36.418 |
| [YOLOv7-lite-s](y7lite_128_coreml.json) | 1.4098 | 68.154 | 95.430 | 91.625 | 84.902 | 26.978 |
| [kc12700 YOLOv12n](kface_128_coreml.json) | 3.1587 | 66.032 | 97.777 | 94.380 | 81.823 | 32.940 |
| [Meituan YOLOv6-N](m6n_128_coreml.json) | 5.6333 | 65.870 | 97.349 | 93.927 | 82.106 | 31.406 |
| [AdamCodd YOLOv11n](a11n_128_coreml.json) | 3.1553 | 65.397 | 97.591 | 94.008 | 81.869 | 34.210 |
| [Yakhyo SCRFD-2.5G](ys25_128_coreml.json) | 3.4281 | 63.643 | 95.483 | 93.749 | 80.312 | 29.888 |
| [YOLOv10m](d10m_128_coreml.json) | 29.4217 | 63.304 | 99.321 | 96.945 | 77.692 | 40.050 |
| [YOLOv10s](d10s_128_coreml.json) | 10.7049 | 61.457 | 98.752 | 96.393 | 76.097 | 37.928 |
| [deepghs YOLOv6n](d6n_128_coreml.json) | 5.8487 | 59.057 | 95.976 | 90.774 | 74.776 | 25.992 |
| [deepghs YOLOv8n](d8n_128_coreml.json) | 4.0414 | 58.769 | 92.206 | 82.883 | 73.216 | 28.620 |
| [YOLOv10n](d10n_128_coreml.json) | 3.2627 | 58.570 | 97.108 | 92.759 | 72.570 | 31.008 |
| [Yakhyo SCRFD-500M](ys05_128_coreml.json) | 0.7335 | 54.393 | 93.375 | 89.995 | 68.915 | 22.825 |
| [YOLO11n-pose](pose11n_128_coreml.json) | 3.2799 | 50.247 | 89.457 | 83.995 | 64.039 | 25.279 |
| [RetinaFace-M0.25](r025_128_coreml.json) | 1.0586 | 32.636 | 90.943 | 83.197 | 41.672 | 12.542 |
| [Metrika Medium](metrM_128_coreml.json) | 1.2345 | 21.061 | 84.879 | 78.378 | 26.892 | 11.184 |
| [Metrika Small](metrS_128_coreml.json) | 0.5363 | 19.155 | 80.556 | 73.213 | 24.459 | 8.568 |
| [Metrika Tiny](metrT_128_coreml.json) | 0.3381 | 17.712 | 79.104 | 70.287 | 22.617 | 7.289 |

在 1,024 張完整 dev 上，最好的新候選 YOLO-FaceV2 的全體 AP50 是 78.835%，低於[既有原始 YOLOv5m 的 81.375%](../../budget/yolo/deployed.json)。這和公開驗證排名不同。由於標註遮罩、樣本和可能的預訓練覆蓋都有差異，這項反轉既不能證實也不能排除訓練資料混用。

## 規格、去重與取得方式

篩選調查 27 份公開 ONNX，核對檔案雜湊及真實執行形狀。20 份在 24G 內並完成初篩，一份 29.42G 的 YOLOv10m 額外測量。另三份計算量太高，其中 Meituan YOLOv6-M 為 34.942G、YOLOv8m 為 39.341G、YOLO26l 為 43.044G。這裡的卷積量不含矩陣乘法、解碼、非線性與 NMS。

三份有重匯出疑慮未用作新模型。scrfd10k 和 yun26 的卷積核與上一輪對照逐項相同。d11s 有 54 / 88 個卷積核摘要完全相同，其餘權重以相同名稱對齊後，88 組卷積核最大差為 1.1921e-7，保守排除。這不證明所有其他預訓練過程互相獨立。[精確數值比對](reexports.json) · [圖與算量清單](inventory.json) · [釘選來源與檔案雜湊](../../../experiments/selective/frontier/assets.json)

YOLO-FaceV2 有 98 個卷積及六個矩陣乘法，10,368,259,840 卷積 MAC 和 10,752 MatMul MAC。步幅為 4、8、16，原始錨框共 100,800 個。Meituan YOLOv6-S 的 16,069,171,200 MAC 已包含兩個 2 × 2、步幅 2、無重疊的上採樣轉置卷積，共 52,428,800 MAC。YOLOv10 的三個匯出在圖內限制 300 個候選，不等同稠密輸出。

置中補邊沿用本專案對照。RGB / 255 的 YOLO 用像素值 114，SCRFD 使用原始像素黑邊、RGB 減 127.5 除 128，RetinaFace 使用 BGR 減均值，YuNet 類模型使用 BGR。Yakhyo 原生腳本的補邊位置與此不同。Metrika 原卡使用別的資料及標註條件，且其單圖示例會直接改變長寬比；這裡統一等比例，因此初篩不是對原卡的重現。各分支只比較偵測框。

### 外部參照與限制

- [YOLO-FaceV2 原論文](https://arxiv.org/abs/2208.02019)討論 P2、尺度及遮擋。此處已[驗證檢查點來源](provenance.md)，保留 WIDER 訓練混用疑慮。沒有將來源報表轉錄為實測成績。
- [Meituan YOLOv6-face 原作者說明](https://github.com/meituan/YOLOv6/tree/yolov6-face)和[0.3.1 原始發行](https://github.com/meituan/YOLOv6/releases/tag/0.3.1)提供 N、S、M 等 ONNX。[原始頭定義](https://github.com/meituan/YOLOv6/blob/yolov6-face/yolov6/models/effidehead.py#L98-L141)顯示 N/S 以邊距回歸，輸出單一前景分數。原碼庫標示 GPL-3.0。
- [derronqi YOLOv7-face](https://github.com/derronqi/yolov7-face) 的公開系列從 16.8 GFLOPs 直接跳至 103.4 GFLOPs。其 640 表和本機 24G 卷積乘加定義不同。另取得[轉檔者](https://github.com/clibdev/yolov7-face)的 tiny 和 lite-s。
- [SCRFD 論文](https://arxiv.org/abs/2105.04714)特別區分不同解析度和運算分配。新取得的 [Yakhyo SCRFD](https://github.com/yakhyo/scrfd-pytorch) 為另行訓練，作者提供的 640 單尺度 10G Hard 為 83.24%。其程式碼標示 MIT，訓練資料受 WIDER 非商業研究條件限制。
- [deepghs 的 YOLO 集合](https://huggingface.co/deepghs/yolo-face)引用 [akanametov](https://github.com/akanametov/yolo-face)。模型卡、原 repo 及匯出 metadata 各有不同授權描述，這裡僅做本地研究。其 COCO 風格 AP 不能直接當成 WIDER 三難度。另參見[原始 YOLOv10 輸出](https://github.com/ultralytics/ultralytics/blob/v8.3.67/ultralytics/nn/modules/head.py#L132-L156)、[RetinaFace-M0.25 鏡像](https://huggingface.co/tysirai/RetinaFace-MobileNet0.25-ONNX)、[Metrika 模型來源](https://huggingface.co/metrika-labs/FaceDetector-medium)。
- 各卡片和 repo 的授權標示不等於已釐清模型再散布或商用權限。報告與程式未附權重、訓練資料或逐圖輸出。

[轉換器、原始候選格式、重現命令及失敗紀錄](../../../experiments/selective/frontier/README.md)
