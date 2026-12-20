# 重現公開 WIDER 融合實驗

[研究摘要](../../../reports/selective/consensus/README.md) · [第一版](fusion.py) · [第二版入口](improved.py) · [原生實作](improved.cpp) · [獨立評分核對](verification.py)

## 直接使用

```python
from experiments.selective.consensus.improved import fuse

predictions = fuse(rows, width, height)
```

輸入 `rows` 為已還原至原圖座標的 float32 N×14 陣列。每列依序為 `x, y, w, h, score, view_id, model_id, flip_x, scale, crop_x0, crop_y0, crop_x1, crop_y1, stride`。每張圖的視角代號跨模型唯一。`flip_x` 為 0 或 1，`scale` 是輸入像素除以原圖像素，裁切範圍為原圖半開座標，未知步幅填 0。各路已用 0.05 分數門檻與 0.4 NMS，至多 750 筆。輸出為依分數遞減的 float32 N×5 陣列，座標是左上角與寬高。

第二版首次使用會在 `data/selective/consensus/lib/` 本機編譯 C++17 動態庫，需 clang++ 或 g++。模型代號沿用 [pool.MODEL_IDS](../explore/pool.py)，其中 0、1、2、3 分別是 YOLOv7、SCRFD-10G、SCRFD-0.5G、SCRFD-34G。換模型時不可重用錯誤代號。第二版校正來自公開開發觀測，未驗證的模型與影像排列須另作檢查。第一版完全不讀標註，使用 `from experiments.selective.consensus.fusion import fuse`。兩個推論入口都只使用當前影像的候選與固定程式，不會載入開發集標註。

## 本機重現

從專案根目錄執行。需備妥原專案 Python 依賴、WIDER 驗證影像壓縮檔及標註、四路 [warm](../explore/warm.py) 原始公開快取與原專案的 native NMS。下列命令不會執行其他資料集。macOS 以 `-dynamiclib` 建置只供離線評分的庫，Linux 可改用 `-shared -fPIC`。

```sh
mkdir -p data/selective/consensus
.venv/bin/python -m unittest -q experiments.selective.consensus.test_fusion experiments.selective.consensus.test_improved
.venv/bin/python -m experiments.selective.consensus.public v1 dynamic
clang++ -O3 -std=c++17 -dynamiclib experiments/selective/consensus/dev_metrics.cpp -o data/selective/consensus/_dev_metrics.so
.venv/bin/python -m experiments.selective.consensus.dev
.venv/bin/python -m experiments.selective.consensus.compare
.venv/bin/python -m experiments.selective.consensus.freeze
.venv/bin/python -m experiments.selective.consensus.public v2
.venv/bin/python -m experiments.selective.consensus.verification
.venv/bin/python -m experiments.selective.consensus.timing
.venv/bin/python -m experiments.selective.consensus.deliver
```

`public` 建立 `quartet.npz`，只快取影像大小與四路候選。`freeze` 核對第一版、第二版、參數、643 張名單與原始候選快取的摘要。`verification` 以原圖和事件兩種抽樣單位，分別估計配對差的百分位區間，全量結果必須吻合專案既有 `wider_ap.evaluate`。`timing` 先暖機，每輪打亂影像順序並交替方法順序，逐圖核對輸出。`deliver` 以 `explore.compare.store` 產生 `data/selective/consensus/quartet_consensus_v2.npz`，再用 `read` 逐圖復核。

`pilot`、`rank_search`、`context_search`、`calibration_scan`、`geometry_scan`、`check_context` 和 `association_scan` 為開發過程的試驗腳本。它們以 `sha256(("WIDER-public-v2" + key).encode())` 前四個位元組作大端整數，除以 5 餘數非零的 2,583 張用於調參。搜尋跨模型權重、候選尺寸、鄰近支持及重疊門檻，以公開 AP 的組合指標和多組解的穩定區域手動選取整數或約整係數。第一版及原 dynamic 的全體結果已見過，不把 643 張另稱獨立盲測。重現固定版本不需重跑選參。原生實作使用凍結的 33 個參數，開發試驗輸出的數值不會在推論時動態讀取。
