# YOLOv6-Face M/L 與多視角研究

這個目錄與上一組 27 權重的實驗分離。請先看[模型來源、風險與封存結果](../../../reports/selective/heavy/README.md)。實驗需要專案既有的 ONNX、ONNX Runtime、OpenCV、NumPy、SciPy 及原生 NMS。Core ML 必須在支援對應 provider 的 Mac 執行。所有命令從儲存庫根目錄執行。

## M/L 的 640 原生讀出

```python
import numpy as np
from experiments.selective.heavy import models
from experiments.l4.common import finish

key = "m6l"
theta = np.zeros((3, 5))
detect = models.capture(key, path=models.FILES[key], coreml=True)
boxes = finish(models.replay(key, detect(bgr), theta))
```

- `bgr` 由呼叫端提供，為 H×W×3 uint8。輸入等比例 640 置中補邊、像素 114、RGB 除 255。實體部署路徑回傳 N×6，依序為原圖像素左上 x、y、寬、高、分數和層索引。讀取原圖時給定 `path=models.FILES[key]`。
- 省略 path 會在記憶體圖上增加三個診斷輸出。N×75 的前六欄同上，第七欄是原圖中一步幅對應的像素數，其後為 68 個邊距 logits。每條邊 17 個分箱。僅保留分數嚴格大於 0.005 的候選。這些診斷輸出不進入部署檔。
- `replay(k, raw, t)` 用於離線回放。三列分別為步幅 8、16、32，每列依序為 dx、dy、dw、dh、rho。非零幾何需要診斷欄位。回傳 >0.05 的候選再依分數取前 5,000，greedy NMS IoU 0.4，最多 750 個結果。
- `compiled(k, t, dest)` 寫入實體 ONNX。全拒絕直接回傳原始路徑，不建立重複檔。部署已折疊檔時，僅可用零參數回放，以免重複修正。三組實驗的 rho 始終為 0。非零分數測試只用於程式驗收。

### 來源、合成驗收與校準

```bash
.venv/bin/python -B -m experiments.selective.heavy.models
.venv/bin/python -B -m experiments.selective.heavy.origin
.venv/bin/python -B -m experiments.selective.heavy.verify
.venv/bin/python -B -m experiments.selective.heavy.verify --coreml
.venv/bin/python -B -m experiments.selective.heavy.calibration
```

每款模型順序擷取 [384 張解析場和 320 張無標註 WIDER 訓練照](../responses.py)。人臉標註、評分、驗證集與新盲測沒有進入此程序。`calibration.load(k, "field")` 和 `calibration.load(k, "real")` 檢查與載入成果。原始項目位於 `data/selective/heavy/responses/`，格式為無損壓縮 FP32 的 names、counts、raw，以 counts 的前綴和分回各張影像。每份 .ok 綁定模型、腳本、來源順序和結果雜湊。八個參照模型使用現有且驗證過的公開校準反應。

### 事先鎖定及寫回

以下產生步驟用於全新研究工作區。已有封存的工作區請執行 verify、coverage 和測試，即可保留原有決策。

```bash
.venv/bin/python -B -m experiments.selective.heavy.study design
.venv/bin/python -B -m experiments.selective.heavy.study decide
.venv/bin/python -B -m experiments.selective.heavy.study seal
.venv/bin/python -B -m experiments.selective.heavy.study verify
.venv/bin/python -B -m experiments.selective.heavy.coverage
.venv/bin/python -B -m experiments.selective.heavy.test_heavy
```

`cert17` 把原本 16 分箱的分布投影和區間法延伸到 17 分箱。共用的分類和回歸特徵經實圖追溯。判斷使用原參考水準、容忍區間和最壞增益門檻。獨立測試另用符號函數二分核對區間極值。`peers` 在執行前檢查目標相關函式的抽象語法樹與舊版相符，參照中不含任何 YOLOv6。

每次只暫存一張完整修改圖。正式保留完整雜湊與最後輸出層的 XOR 差分，從官方 ONNX 可以逐位元重建。已有本機合成回放與原始實體圖對照，不以探針代替正式推論。

### 公開 WIDER 工作包

```bash
.venv/bin/python -B -m experiments.selective.heavy.job pack
```

pack 只做本機封裝。官方模型與驗證圖以來源 URL 和 SHA-256 釘選，包內含公開 MAT、差分和必要程式。加入 `--boxes` 會同時帶回所有 FP32 座標。預設回傳逐圖分數和兩個 IoU 門檻的難度命中旗標，足以重算 AP 和配對重抽樣。由排程端指定 `run --folder <已建工作包資料夾>` 才會在 Colab 啟動獨立 L4。回收後可用 `ingest --folder <資料夾>` 再驗資料。

## 高解析度與多瓦片

[resolution.py](resolution.py) 用固定形狀重新指定卷積圖。介面不依賴本機應用程式，供計算工作端直接複用。

```python
from pathlib import Path
from experiments.selective.heavy import resolution
from experiments.selective.heavy.views import prepare

source = Path("data/l4/anchors/y7.onnx").read_bytes()
graph, record = resolution.resize("y7", source, 960, 1280)
blob, scale = prepare(bgr, 960, 1280)
# Pass graph to ONNX Runtime. Forward exactly once per view.
rows = resolution.proposals("y7", outputs, 960, 1280, scale, cut=0.005)
```

尺寸參數均按高、寬，且須為 32 的倍數。y7 的網格大小由實際特徵推導，保留原始像素錨框。m6l 和 m6m 要同時調整 12 個 reshape、1 個中心網格、6 個步幅表和 1 個常數。上述不改卷積參數。對 Core ML 請使用 `coreml=True`，CUDA 或 CPU 維持預設值，只有前者需要轉換保留名稱。

```bash
.venv/bin/python -B -m experiments.selective.heavy.views --plan
.venv/bin/python -B -m experiments.selective.heavy.views
.venv/bin/python -B -m experiments.selective.heavy.view_scores y7 m6l --bootstrap-ap
.venv/bin/python -B -m experiments.selective.heavy.post_budget y7 m6l
.venv/bin/python -B -m experiments.selective.heavy.challenge plan
.venv/bin/python -B -m experiments.selective.heavy.low register
.venv/bin/python -B -m experiments.selective.heavy.challenge run
.venv/bin/python -B -m experiments.selective.heavy.challenge score
.venv/bin/python -B -m experiments.selective.heavy.post_budget y7 m6l --challenge
.venv/bin/python -B -m experiments.selective.heavy.low run
```

首組從既有 WIDER train-dev 抽取 64 張。第二組是條件式敏感度，從不重疊的舊開發圖中選取含 1 至 50 個高不足 10 像素臉的 48 張。不同抽樣不可混為一個盲測。兩組均使用原始模型和相同的 18 份控制，不擬合分數。每次完成一個視角後保存完整摘要與核對碼，重新執行會跳過已驗證的相同資料。

`post_budget` 只分析已保存的框，檢查前截斷是否過早剔除未重複的框。`low` 另外分析第二組低分尾部，固定分數下限 0.005 與 0.05、全域保留 5,000 或不截斷。後者會先在已排序的前綴上執行 NMS，保留不足 750 則擴大前綴，直到候選用完。應逐張驗證所有先前結果都是新結果的前綴。這是對既有貪婪排序的等價運算，不保證不同影像之間的整體 AP 增益。
