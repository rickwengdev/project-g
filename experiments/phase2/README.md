# CVRM 第二輪｜跨資料集與硬體驗證

[中文摘要](../../reports/phase2/README.md) · [英文研究初稿](../../output/pdf/cvrm-transfer-study.pdf) · [方法與理論](../../reports/跨領域%20辨識%20算子設計.md)

研究分支只改動實驗模組。正式版 `./face`、名單、v1.2 偵測和身分模型均未修改。資料、權重、預測和編譯產物只留在本機。**沒有對外投稿。**

## 先看哪些檔案

- [主協議](protocol.json) 和 [15 份封存檔校驗碼](sources.json) 在訓練前提交為 `00d559a`。這是內部事前規則，沒有獨立預註冊。每組使用指定測試集，五個種子在同一切分重複訓練。主對比為每個資料集的 anchored 正確率減 equal 正確率，再對 15 組等權平均。
- [模型](model.py) 延續相同卷積前端、前饋層及池化讀出。每頭使用一個可學係數 `t = tanh(s)`。當 `s = 0` 時輸出等於固定混合。正值向原交叉門控靠近，負值會反向外推。負值可能讓權重總和大於一，原來的單純形下界不適用。
- [主實驗](study.py)、[補充的 Mamba 區塊](ssm.py)、[MiniRocket 對照](rocket.py) 與 [逐筆核對](verify_panel.py)。Mamba 是 [mambapy](https://github.com/alxndrTL/mamba.py) 1.2.0 的單個 `MambaBlock`，狀態寬度 4、擴展倍數 1、純 PyTorch 平行掃描，沿用主網路外部殘差。該模組因果，前端與讀出仍看整段訊號。沒有宣稱重現完整 Mamba、官方 CUDA 速度或最優參數。
- [追加的 10 組規則](extension.json)、[校驗碼](extension_sources.json)、[雙特徵庫實驗](extension.py)。資料在主面板結果出來後另選，因此屬探索性。兩庫分別取 5,040 與 4,956 維，第二庫種子為原種子加 10,000。所有特徵使用 aeon MiniRocket，訓練資料擬合不置中的標準化器，接 RidgeClassifierCV 以 10 個對數間隔懲罰值選模。每筆標準化的訊號切為八塊，末尾不足用遮罩排除。等權、交叉版本把扣除上下文預測後的殘差交給第二庫。
- [舊任務](legacy.py) 保留最初 90 次結果，增加兩個種子、anchored 和線性注意力，合計 200 次。舊任務的所有數字只作回歸檢查，不能併入 15 組主要比較。[驗證端下界核對](diagnose.py) 只用舊任務原版 cross、種子 137。單位為一個區塊、一折及一頭，不是獨立使用者或獨立測試樣本。
- 初始 15 組、追加 10 組均取自 [UCR/UEA 時間序列資料站](https://www.timeseriesclassification.com/dataset.php)。[MiniRocket](https://arxiv.org/abs/2012.08791)、[線性注意力](https://arxiv.org/abs/2006.16236)、[Mamba](https://arxiv.org/abs/2312.00752) 和 [測試時回歸](https://arxiv.org/abs/2501.12352) 為主要參考。使用各來源時請檢查其研究與散布規範。

## 重跑

以 Python 3.12、Project G v1.2 和 [首輪 CVRM](../cvrm/README.md) 的快取為起點。新工作區要先按根目錄說明重建 v1.2，再跑首輪。下列指令均由倉庫根目錄執行。獨立環境用來隔離 aeon、Numba 與主專案的 NumPy 版本。

```sh
.venv/bin/python -m pip install -r requirements.lock -r experiments/cvrm/requirements.lock mambapy==1.2.0
python3.12 -m venv data/phase2/aeon
data/phase2/aeon/bin/python -m pip install -r experiments/phase2/aeon.lock
./experiments/phase2/reproduce.sh
```

完整重跑會更新本機實驗快取和報表。舊任務補測會重用現存的 `data/phase2/legacy` 檔案，若要獨立重現請用新工作區。原輪的每個種子是獨立單執行緒程序，重跑腳本會循序執行，以降低尖峰記憶體。訓練時間欄包含機器負載差異，不能拿來比較方法。排除同時訓練後才量測推論時間。

## 原生核心

```sh
./experiments/cvrm/build.sh
./experiments/phase2/build.sh
.venv/bin/python -m unittest -v experiments.cvrm.checks experiments.phase2.checks
clang++ -std=c++17 -O1 -fsanitize=address,undefined experiments/phase2/bounds.cpp -o .native/phase2-bounds
.native/phase2-bounds
```

```python
import torch
from experiments.phase2.model import classifier
from experiments.phase2.packed import Packed

net = classifier((256,), 1, 2, "anchored", 24).eval()
with torch.inference_mode():
    x = torch.randn(2, 256, 1)
    before = net(x)
    net.mixer = Packed(net.mixer)
    torch.testing.assert_close(net(x), before, atol=3e-5, rtol=3e-4)
```

`Packed` 與 `MetalMixer` 是推論快照，更新權重後需重新建構。CPU 使用 FP64 統計與 FP32 回寫，支援 1D、2D，遮罩由參考路徑處理。Metal 使用 FP32，僅限相鄰區塊規則的一維無填充輸入。兩者每頭支援 4、8、16 通道。未實測平台不計入成績。

```sh
.venv/bin/python -m experiments.phase2.hardware --device cpu
.venv/bin/python -m experiments.phase2.hardware --device mps
# 僅在配備 CUDA 的主機使用。此路徑為 PyTorch 參考實作。
.venv/bin/python -m experiments.phase2.hardware --device cuda
```

本次量測只使用本機 M1 Pro。移至 Linux x86 時，先帶入有權使用的公開 GunPoint 與 SyntheticControl 測試資料和種子 137 的模型，或用 `data` 和 `study --seed 137` 在當地重建，再編譯與執行。無需人臉照片。計時使用同一批駐留裝置的輸入，暖機 8 次後按隨機順序交錯執行。每次 GPU 前後均同步。各模型的準確率驗證使用完整測試集，計時取 128 筆。

## 文件

`paper.py` 排版這輪固定數值的研究快照，須用 reportlab、Georgia 和 Arial 字型及本輪兩份 ARM 硬體報告。重生成後須核對文中固有數字及頁面。報告未經同行評審。
