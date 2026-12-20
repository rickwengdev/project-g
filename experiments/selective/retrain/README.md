# YOLO-FaceV2 640 的獨立訓練圖

這份程式用 PyTorch 重建固定的 640 × 640 推論路徑，並把訓練參數重新寫回相同 ONNX 圖。可從不含已學習數值的結構檔開始訓練。套件內的損失函數只驗證梯度傳遞，實際人臉偵測訓練仍需自行指定訓練清單、目標框分配、損失和驗收協定。

## 最小用法

Python 3.10 以上。建模和匯出需要 PyTorch、NumPy、ONNX，驗收另用 ONNX Runtime。Colab 解壓縮後，將目前目錄切換到有 `network.py` 和 `yv2.structure.gz` 的位置。已有 GPU 版 PyTorch 時可沿用。

```python
from pathlib import Path
import torch
from network import Network, STRIDES, ANCHORS, native_outputs

torch.manual_seed(17420)
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
model = Network("yv2.structure.gz", clean=True).to(device).train()
rgb = torch.rand(2, 3, 640, 640, device=device)
raw = model(rgb)
assert [tuple(x.shape) for x in raw] == [(2, 18, n, n) for n in (160, 80, 40)]
# Use the actual training loop before exporting a useful detector.
path = model.eval().export(Path("example-initialization.onnx"))
```

這段只以隨機輸入測試流程，匯出檔未經人臉訓練。單獨建模與部署只需 `network.py`、`yv2_schema.py`、`yv2.structure.gz` 三個檔案。建立最小圖時沒有網路存取。所有測試都由合成張量產生。

### 介面

| 呼叫 | 行為 |
|---|---|
| `Network(source, clean=True)` | 接受純結構或拓撲完全相容的 ONNX，清空所有已學習數值，自行初始化，預設 train 模式 |
| `Network(source)` | 只接受完整相容模型，載入全部卷積、顯式 BN 與線性層參數，預設 eval 模式，供對照或部署 |
| `net(x)` | 傳回步幅 4、8、16 的三個 NCHW 原始 logit 張量 |
| `net.features(x)` | 傳回三組最終檢測頭之前的特徵，通道數為 128、256、512 |
| `native_outputs(raw)` | 只做原生解碼，無須第二次執行主網路。回傳一組已解碼輸出和三組未經 sigmoid 的讀出 |
| `net.native(x)` | 執行一次網路並轉為原生四輸出 |
| `net.eval().export(path)` | 以 BN 運行統計量匯出，維持原 ONNX 的 batch 1、輸出名稱和圖，不可覆寫來源 |

輸入是 RGB 浮點陣列，像素除以 255，形狀為 [B, 3, 640, 640]。沿用本專案部署時，等比例縮放、像素 114 置中補邊，框座標須作相同變換。訓練態支援可變批量。每層有三個錨框，`head.reshape(B,3,6,H,W).permute(0,1,3,4,2)` 得到 [B, 3, H, W, 6]，最後一維依序為中心 x、y，寬、高，物件與單類人臉 logit。錨框尺寸採用 `ANCHORS` 的輸入像素單位。

`native_outputs` 第一個輸出為 [B, 100800, 6]。中心為 (2 sigmoid(z) − 0.5 + 網格座標) × 步幅，寬高為 (2 sigmoid(z))² × 該錨框寬高。兩個分數分別經過 sigmoid。若要重現本專案的候選排序，須取物件與類別機率的乘積。其餘三個輸出形狀為 [B, 3, H, W, 6]，H 及 W 依序為 160、80、40。原圖不包含外部 NMS。

### 訓練注意事項

- `clean=True` 的卷積和線性層由 PyTorch 自行初始化。95 組 BN 均從單位縮放、零偏置、均值 0、變異數 1、計數 0 開始。頭部四個幾何偏置初始化為 0。物件偏置採 logit(faces / H²)，單類偏置採 logit(cls)，預設 faces = 8、cls = 0.99。這只是初始稀疏先驗，可在建構時覆寫。
- 三個動態門控在最後一層 BN 後做全域平均。訓練時若每個裝置只有一張圖，該支路的平均值會退化成 BN 偏置附近。建議實際批量至少 2，梯度累積無法替代同一批內的統計量。部署時使用運行統計量，可正常處理單張影像。
- 25 個 ONNX Identity 指向共用的 BN 參數。模型依原圖綁定，以確保訓練後能匯回完全相同的拓撲。建立最佳化器時使用 `net.parameters()`，避免逐 `state_dict` 名稱重複更新同一份資料。可選的 `from training_tools import make_ema, update_ema` 提供 `ema = make_ema(net)` 和每次有效參數更新後的 `update_ema(ema, net, decay)`，只對每個唯一浮點張量更新一次。傳入未包裝、已移至目標裝置的模組。
- 要延續訓練，保留乾淨訓練圖的 `state_dict`、最佳化器、隨機狀態和資料清單。折疊後的部署檔無法唯一還原原來的 68 組訓練用 BN。匯出後重新建立 `Network(export_path)` 可複驗推論。
- 純結構起點保留架構和固定錨框，排除了已學習數值。若使用蒸餾，需另外核實教師訓練、預訓練及選模資料。僅清空學生參數不足以排除教師曾接觸驗證集。為維持可信盲測，教師、資料增強、BN 校正、選模和閾值選擇都應在允許的開發資料內完成。

## 不需原始權重的驗收

在解壓目錄內執行以下命令。驗收會使用暫存目錄，結束後僅保留報告。

```bash
python -B test_network.py --plan yv2.structure.gz -v
python -B verify.py --plan yv2.structure.gz --work scratch --report checks
```

第一條驗證折疊、梯度、輸出格式、共用參數、EMA 和失敗保護。第二條以完整圖做合成資料前向、兩次反向與更新、ONNX 匯出、載回與算量核算，並將原資料區全換成 NaN 驗證乾淨初始化。預測誤差和結構檢查寫入 `verification.json`，每個參數的來源和用途寫入 `dependencies.json`。跨硬體、版本的數值和雜湊可能不同，同一環境下的對照必須一致。

## 從來源圖建立純結構與本地對照

以下命令從本儲存庫根目錄執行，僅這段需要已核實的發布版 ONNX。驗收時使用 `--source` 才會另行跑發布版對照。乾淨訓練端可完全省略這個檔案。

```bash
.venv/bin/python -B experiments/selective/retrain/yv2_schema.py data/selective/frontier/yv2.onnx data/selective/retrain/yv2.structure.gz
.venv/bin/python -B experiments/selective/retrain/test_network.py --plan data/selective/retrain/yv2.structure.gz -v
.venv/bin/python -B experiments/selective/retrain/verify.py --source data/selective/frontier/yv2.onnx --plan data/selective/retrain/yv2.structure.gz --work data/selective/retrain --report reports/selective/retrain
.venv/bin/python -B experiments/selective/retrain/pack.py --plan data/selective/retrain/yv2.structure.gz --output data/selective/retrain/retrain_clean.zip
```

來源圖為 [clibdev 1.0.0](https://github.com/clibdev/YOLO-FaceV2/releases/tag/1.0.0) 中可追溯至[作者 v1.0](https://github.com/Krasjet-Yu/YOLO-FaceV2/releases/tag/v1.0) 的轉檔。原圖 SHA-256 為 `8ad769e4e9fd5869baa4243367e041df901a228e121a1602deec85074d2bd7ed`。清空 285 份 FP32 陣列後的結構 SHA-256 為 `de2ac8b9aa616d8f9239caa2d423051507f760cb70ec77f1874060d2f7aa1358`。純結構檔是專用壓縮格式，須先寫入新參數才能當作有效 ONNX 使用。請分開核對外部模型、資料集與程式的權利和可使用範圍。
