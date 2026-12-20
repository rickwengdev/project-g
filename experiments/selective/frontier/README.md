# 640 人臉偵測器的來源核查、原始解碼與離線折疊

請先閱讀[原版模型的實測對照](../../../reports/selective/frontier/README.md)和[YOLO-FaceV2 資料分割疑慮](../../../reports/selective/frontier/provenance.md)。這裡只做公開基準和工程檢查，未執行本輪獨立盲測。不同模型之間的 AP 差距不能歸因給本專案的算子。

## 介面和資料

| 模組 | key | 真實步幅 | 原始快取欄數 | 幾何折疊 |
|---|---|---|---:|---|
| [six.py](six.py) | m6n、m6s | 8、16、32 | 6 | 每個讀出層直接混合左上右下四邊距，保留五個關鍵點 |
| [yakhyo.py](yakhyo.py) | ys05、ys25、ys10 | 8、16、32 | 6 | 每個位置兩個錨框，各自混合四邊距 |
| [yv2.py](yv2.py) | yv2 | 4、8、16 | 18 | 每個錨框各一組仿射近似，保留原有非線性解碼 |

三個模組均提供以下函式。

- `models()` 取得 key 與本地 ONNX 路徑的對應。`source(key)` 額外驗 SHA-256。`inspect(path)` 回傳 `conv_mac`、`matmul_mac`、`total_mac`、節點和檔案資訊。每個乘加記一次，不把 MAC 當作 FLOP 或延遲。
- `capture(key, coreml=True, path=None)` 建立可重用的單圖函式。傳入 uint8 H×W×3 BGR，回傳 float32 候選矩陣，保留分數嚴格大於 0.005 的提案。Core ML 使用 ALL 和 CPU fallback。傳入自訂 path 時由呼叫端驗證來源。
- 六個共同欄為原圖像素左上角 x、y、寬、高、分數、層索引 0 / 1 / 2。yv2 追加錨框索引、網格 x、網格 y、縮放比、左補邊、上補邊和六個原始 logit。輸出加上三組原始讀出來自同一次推論。yv2 分數為物件機率乘人臉類別機率。
- `replay(key, cache, theta)` 離線模擬修正，保留分數嚴格大於 0.05 的候選並回傳 N×6。再交給 [finish](../../l4/common.py) 逐圖取最高 5,000 框，貪婪 NMS 的 IoU 門檻為 0.4，最多留 750 框。
- `compile_model(key, theta, dest)` 僅修改目標 ONNX 的末層卷積權重與偏置。部署時使用新檔和零參數回放，避免重複套用修正。以節點、參數形狀、主幹內容、算量與實測輸出驗收。零額外卷積或矩陣乘法不保證實際耗時相同。

`theta` 是 3×5 的有限浮點矩陣。每列依序為中心位移占原寬高的比例 dx、dy，寬高的自然對數增量 dw、dh，和分數斜率增量 rho。幾何消融用 rho = 0。單一 sigmoid 的 logit 以 logit(0.05) 為中心乘 1 + rho，要求 rho > −1。yv2 只改物件 logit，最終分數乘上類別機率，因此即使斜率為正也可能改變通過門檻的集合。若 −1 < rho ≤ 0，不會將原低於門檻的乘積提升到門檻以上，但可減少通過數。若需驗證任意正 rho，請直接執行折疊後的模型，避免漏掉預篩前的提案。

yv2 以 ONNX 內建的三層九組錨框為準，先檢查 160²、80²、40² 的三組網格，各位置三錨，合計 100,800 個位置。中心相對網格為 2 sigmoid(z) − 0.5，寬高為錨框尺寸乘 (2 sigmoid(z))²。位移乘錨框尺寸除步幅的絕對值須小於 1，寬高倍率平方根須小於 2。[投影演算法](../../adapt/project.py)在合成積分節點上求出仿射近似，然後精確折疊這個近似。

### 最小部署範例

以下假定 `bgr` 是呼叫端已取得的一張 BGR 圖。零矩陣示範不改變預測。

```python
from pathlib import Path
import numpy as np
from experiments.l4.common import finish
from experiments.selective.frontier import yv2

theta = np.zeros((3, 5))
dest = yv2.compile_model("yv2", theta, Path("data/selective/frontier/deploy/yv2.onnx"))
detect = yv2.capture("yv2", coreml=True, path=dest)
raw = detect(bgr)
boxes = finish(yv2.replay("yv2", raw, np.zeros_like(theta)))
```

## 重現

從儲存庫根目錄執行。使用專案現有 Python 環境、ONNX Runtime、NumPy、SciPy、OpenCV 及本地 NMS。Core ML 需要支援該 provider 的 macOS 環境。跨裝置的浮點結果和快取 SHA 可能不同。影像、權重、快取都不隨原始碼提供，下載前請核對各自授權。

### 六個轉接器權重與測試

```bash
.venv/bin/python -B -m experiments.selective.frontier.fetch
.venv/bin/python -B -m unittest -q experiments.selective.frontier.test_adapters experiments.selective.frontier.test_yv2
.venv/bin/python -B -m experiments.selective.frontier.test_adapters
.venv/bin/python -B -m experiments.selective.frontier.test_adapters --coreml
.venv/bin/python -B -m experiments.selective.frontier.test_yv2
.venv/bin/python -B -m experiments.selective.frontier.test_yv2 --coreml
```

第一條依 [assets.json](assets.json) 下載六個 ONNX，驗檔案大小、SHA 和圖。第二條跑十項單元測試。後四條讀取既有 WIDER train dev 和 UFDD dev 各三張，分別執行 CPU 和 Core ML。每個後端在五份四邊距模型上共核對 7,477 個門檻後候選，yv2 核對 2,319 個原始候選和 1,188 個門檻後候選。兩個後端合計的最大回放與部署差異低於 0.0004 像素、分數 0.00000221。參見[四邊距 CPU](../../../reports/selective/frontier/verified_cpu.json)、[四邊距 Core ML](../../../reports/selective/frontier/verified_coreml.json)、[錨框 CPU](../../../reports/selective/frontier/yv2_verification_cpu.json)、[錨框 Core ML](../../../reports/selective/frontier/yv2_verification_coreml.json)。

### 公開驗證與一手來源

```bash
.venv/bin/python -B -m experiments.selective.frontier.public m6s yv2
.venv/bin/python -B -m experiments.selective.frontier.projection
.venv/bin/python -B -m experiments.selective.frontier.check_results
.venv/bin/python -B -m experiments.selective.frontier.provenance
.venv/bin/python -B -m experiments.selective.frontier.lineage
.venv/bin/python -B -m experiments.selective.frontier.preweights
```

- `public` 依序取得 WIDER 公開驗證 3,226 張的原始候選，需要 [WIDER 壓縮檔路徑](../../single/dataset.py)和[官方難度矩陣](../../frontier/wider_ap.py)。`data/selective/frontier/{key}_public_raw.npz` 內的 `names`、`counts` 都是一維陣列，`raw` 為按圖串接的二維矩陣，以 `np.split(raw, counts[:-1].cumsum())` 還原。重跑先驗同名 .sha256 後使用既有快取，不會再次推論。0.005 的探索分支與 0.05 主測分開。
- `projection` 僅讀上述 yv2 原始候選，不讀標註、不擬合參數。用測試中的位移、縮放與 rho = 0，量化理想幾何和投影的差異。995,015 個門檻後、截斷前提案中，4,137 個的所求位置或大小超出解碼範圍。中心絕對誤差平均為原寬的 0.253% 和原高的 0.269%。這是指定參數的[幾何近似誤差](../../../reports/selective/frontier/projection.json)，與上面的折疊數值誤差、相對真值的定位誤差各自獨立。
- `check_results` 需要 [HISTORY](check_results.py) 釘選的三個既有預測檔。此步複驗 AP50、TP、FP 和事件配對區間，不重跑歷史模型。若缺少歷史檔，可單獨重現 `public`。
- `provenance` 使用 `data/split.zip` 的 WIDER 官方清單和作者釋出檔。`lineage` 核對完整卷積、MatMul 與 BN。兩者皆只讀固定雜湊的壓縮檔位元組及靜態欄位，不載入 Python 模型物件、不執行上游程式。
- `preweights` 在 `lineage` 之後執行。它額外核對作者 v1.0 和 v2.1 的預訓練檔案、儲存步幅與共享卷積。檢查[結果](../../../reports/selective/frontier/preweights.json)只來自靜態資料，未額外執行這些模型。

### 全部候選初篩與表格

```bash
.venv/bin/python -B -m experiments.selective.frontier.fetch --all
.venv/bin/python -B -m experiments.selective.frontier.audit
.venv/bin/python -B -m experiments.selective.frontier.reconcile
.venv/bin/python -B -m experiments.selective.frontier.screen --coreml --n 128 m6n m6s d6n metrM d10s d10m kface ys10 scrfd10gn a11n pose11n d8n ys25 ys05 r025 metrS metrT d10n yv2 y7tiny y7lite
.venv/bin/python -B -m experiments.selective.frontier.screen --coreml --n 1024 m6s ys10 yv2
.venv/bin/python -B -m experiments.selective.frontier.report
```

完整審核要先備妥上一輪 [FILES](../../adapt/core.py) 的模型和 `data/budget/other/yolo11s.onnx`，只讀權重做重複判斷。初篩依 [robust.data](../../robust/data.py) 的 WIDER train dev 固定順序。每個檔案的 seconds 包含載入、讀圖及部署開銷，不用於正式速度結論。`report` 需完整的候選初篩、公開快取、配對報告和原模型 SHA，相符後才產生表格。

## 已遇到的失敗與處置

- Meituan 原圖的中間值名 `tensor` 會使 Core ML 的 ML Program 解析失敗。記憶體副本只改一組寫入與讀取的名稱為 `frontier_ltrb_raw`。CPU 對照確認原圖與副本該次輸出逐值相同，不改原檔。
- 部分圖用 Identity 共用常數卷積核，初版摘要檢查會拒絕。現在只追溯來源確定為常數的 Identity，仍拒絕動態卷積核。
- 檢查發布檔的初版程式把模組編號和同名的儲存編號混淆，導致 BN 計數不全。現版要求數字字串位於儲存欄位並緊跟對應的靜態記號才納入核算，完整驗證 95 個計數。
- 初版誤差診斷會在空提案上求最大值。現在先驗形狀，空圖跳過極值，保留空矩陣測試。低門檻探索也對少於 48 個提案的 OpenCV 路徑明確傳入 0.005。
- 本機作業系統快取及 ONNX Runtime 遙測 ID 寫入曾出現警告。這些工作仍完成，驗收以張數、檔案雜湊、預測形狀及交叉評分為準。未完成的下載不列入測試。
