# CVRM｜交叉驗證殘差混合算子

[互動範例](demo.html) · [研究與推導](../../reports/跨領域%20辨識%20算子設計.md) · [五個任務的實測](../../reports/CVRM.md) · [訓練結果](../../reports/cvrm_runs.json)

用瀏覽器開啟本機的 `demo.html` 可調整驗證折和目標折，觀察權重、拒用與預測誤差。GitHub 只顯示 HTML 原始碼。

此目錄的模型獨立於 `face` 和 v1.2 的權重與名單。程式包含三個共享同樣投影的變體。比較時要在訓練前選定變體，訓練後直接更換權重策略可能讓表現大幅下降。

| `mode` | 權重如何取得 |
| --- | --- |
| `cross` | 兩個來源預測目標塊，在另一半位置解出雙變數有約束二次最小化問題，再更新這一半 |
| `equal` | 相同兩路仿射預測，各取一半，不解二次問題 |
| `self` | 在接受更新的同一半位置計算權重，用來測試直接讀取本折值的影響 |

## 單獨試用

在根目錄以 Python 3.12 建立虛擬環境。完整實驗使用主專案的 NumPy、scikit-learn、OpenCV、ONNX Runtime 等依賴；單獨使用可微分算子只需要 PyTorch。原生核心需要支援 C++17 的編譯器，本次驗收於 macOS arm64 完成。

```sh
.venv/bin/python -m pip install -r requirements.lock -r experiments/cvrm/requirements.lock
./experiments/cvrm/build.sh
.venv/bin/python -m unittest -v experiments.cvrm.checks
```

```python
import torch
from experiments.cvrm.operator import CrossValidatedMixer
from experiments.cvrm.fused import FusedMixer

x = torch.randn(2, 8, 8, 24, requires_grad=True)
layer = CrossValidatedMixer(24, (8, 8), block=4, heads=3, mode="cross")
out = x + layer(x)
out.square().mean().backward()

with torch.inference_mode():
    fast = FusedMixer(layer.eval())
    torch.testing.assert_close(fast(x), layer(x), rtol=2e-4, atol=2e-5)
```

輸入採通道在末端的 `[B,N,C]` 或 `[B,H,W,C]`，其中通道數須為頭數的整數倍。塊長必須為正偶數、可整除各空間邊長，且至少形成三個塊。未整除時先補齊並傳入同尺寸、無通道軸的布林 `valid`，True 代表有效位置。被遮罩位置的混合更新為零，外層殘差要另外處理。所有頭都拒絕時回傳零更新。每個位置仍有自己的鍵；保證只針對固定鍵時的值排除，沒有承諾對原始像素獨立。

`FusedMixer` 共用原有線性投影，限 CPU FP32 推論。原生核心由每折的六項統計直接求解，雙精度累加，沒有全位置配對矩陣。訓練使用可微的 PyTorch 參考實作。全序列模式會讀未來訊號，未用於即時串流。圖或點雲需要另建隨拓樸變動的分區。

## 重現實驗

若已有本機 Project G v1.2，執行 `./experiments/cvrm/reproduce.sh`。新工作區需先依 [主專案說明](../../README.md) 取得有權使用的研究資料。若只驗證四個非人臉資料集，執行 `.venv/bin/python -m experiments.cvrm.data digits speech activity ford` 準備資料，然後在 Python 內調用 `experiments.cvrm.train.run(task, kind, seed)`。只有完整五組實驗會輸出彙總報告。

- [digits](https://scikit-learn.org/stable/modules/generated/sklearn.datasets.load_digits.html) 由套件內建，種子 1729 分層留出四分之一。未按書寫者分組。
- [Spoken Arabic Digit](https://archive.ics.uci.edu/dataset/195/spoken+arabic+digit) 依來源訓練和測試檔的標籤區段切分，13 維 MFCC 線性插值到 32 個位置。
- [UCI HAR](https://archive.ics.uci.edu/dataset/240/human+activity+recognition+using+smartphones) 使用來源指定的人物切分，取 9 通道慣性感測器訊號。
- [AgeDB](https://huggingface.co/datasets/lhx05/agedb-224-by-identity) 沿用本機去重、人物隔離與訓練集篩選。從 v1.2 取凍結骨幹節點 448 的空間特徵，每八個通道平均，再雙線性縮放至 8×8。未使用 v1.2 年齡預測值，亦未更新正式年齡模型。
- [FordA](https://github.com/hfawaz/cd-diagram/tree/master/FordA) 使用指定的 3,601 筆訓練和 1,320 筆測試引擎訊號，保留全部 500 個時間點。來源校驗值存於 `data.py`。

只用訓練集計算通道均值與標準差。六組模型均用同一規格的前端、層正規化、前饋網路及讀出，隨機種子為 137、281、523。AdamW 學習率由 0.003 餘弦下降至 0.0003，權重衰減為 0.01。FordA 訓練 6 輪、批量 32；手寫數字 18 輪，其餘 10 輪，批量 128。交叉熵用於分類，年齡以訓練組標準化後用平滑 L1 損失。時間測試另在訓練全部結束後單獨進行。

資料檔、訓練快取、權重與逐筆結果只存於本機 `data/cross/`。本機 C++ 動態庫位於 `.native/`。不應分享包含人臉的資料、逐筆特徵或派生模型。依照各來源授權使用。

原生核心的邊界和未定義行為檢查僅需要 C++ 編譯器和 sanitizer 支援。

```sh
mkdir -p .native
clang++ -std=c++17 -O1 -fsanitize=address,undefined experiments/cvrm/bounds.cpp -o .native/cvrm_bounds
.native/cvrm_bounds
```
