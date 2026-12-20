# finalset 資料介面

兩批是單獨封存的四域人臉定位研究資料。[來源、樣本數、授權與風險](../../../reports/selective/finalset/README.md)另列。只有研究控制器可以在方法凍結時寫入對應批次的實驗登錄，研究資料建置流程不會開啟任何批次。第一批使用 freeze.json，第二批使用 confirm_freeze.json。兩者各須含 stage 與 finalset，分別綁定 primary 或 confirm 與專屬 lock 的 SHA-256。建議研究控制器同時固定訓練資料、方法、參數、模型指紋、程式與評分計畫。

```python
from experiments.selective.finalset import panels

reader = panels.primary  # 第二批需獨立授權後再改用 panels.confirm
meta = reader.verify(check_images=True)
for split in reader.SPLITS:
    gt = reader.ground_truth(split)
    blocks = reader.scene_ids(split)  # 對應 sorted(gt)，僅同域內可比較
    restricted = reader.sensitivity_ids(split)
    for key, bgr in reader.images(split):
        boxes, valid = gt[key]  # float64 [N,4] xywh，bool [N]
```

預設模組方法對應 primary。分層後若要重抽相同場景，用每一個群組的抽中次數作為該組所有影像的共同權重。每個方法必須使用相同抽樣圖號與相同真值分母。敏感度比較時，同步對預測與真值取 restricted 子集，不可把被排除的影像當作空圖。

完整重建只能在具有原始歷史資料的獨立乾淨工作區執行。原始影像需另行合法取得。已有封存時 seal 會拒絕覆寫。依序使用以下模組。

```sh
.venv/bin/python -m experiments.selective.finalset.assets
.venv/bin/python -m experiments.selective.finalset.assets images
.venv/bin/python -m experiments.selective.finalset.oi
.venv/bin/python -m experiments.selective.finalset.catalog
.venv/bin/python -m experiments.selective.finalset.local
VECLIB_MAXIMUM_THREADS=2 .venv/bin/python -m experiments.selective.finalset.screen
.venv/bin/python -m experiments.selective.finalset.seal
```

合成例不需真實資料、下載或任何開啟鎖。

```sh
.venv/bin/python -m unittest experiments.selective.finalset.test_panels experiments.selective.finalset.test_screen
```
