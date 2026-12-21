# 多人臉與小臉召回評估

[本次 WIDER Hard 結果](../../../reports/selective/exploratory_eval/README.md)含五組方法的固定誤報召回、逐臉救回與消融。這是公開開發集分析。

## 快速接入新預測

在專案根目錄執行。每個候選需涵蓋同一組 3,226 張 WIDER val 原圖。推薦由現有寫入器保存 NPZ，保留完整候選並按信心由高到低排序。每張陣列為原圖像素的 N×5，依序是 x、y、寬、高、score。無檢出時使用 (0,5) 空陣列。

```python
from pathlib import Path
from experiments.selective.explore import compare

compare.store(Path("data/selective/explore/mine.npz"), pred)
```

NPZ 含 keys、counts、pred，分別是圖號、各圖筆數和串接後的 N×5 陣列。缺少 keys 時，順序必須與官方 annotations() 完全一致。下列第一行只算 0.1 FPPI 的點估計，第二行跑完整配對區間。可重複提供 --candidate。每個執行使用不同的 --filename 以保留原報告。

```sh
.venv/bin/python -m experiments.selective.exploratory_eval.wider --candidate mine=data/selective/explore/mine.npz --draws 0 --fppi 0.1 --filename quick_mine
.venv/bin/python -m experiments.selective.exploratory_eval.wider --candidate mine=data/selective/explore/mine.npz --draws 4000 --filename paired_mine
.venv/bin/python -m experiments.selective.exploratory_eval.cutoffs --source paired_mine --target cutoffs_mine
```

報告寫至 reports/selective/exploratory_eval/。以下例子直接讀快速結果。另可用 --iou 0.75 查更嚴格的定位。

```python
import json
from pathlib import Path

r = json.loads(Path("reports/selective/exploratory_eval/quick_mine.json").read_text())
m = r["methods"]["mine"]["0.1"]
print(m["tp"], m["fp"], m["recall"], m["bins"]["short_lt16"])
d = r["paired"]["mine_vs_quartet_vote"]["0.1"]
print(d["all"]["rescued"], d["all"]["lost"], d["all"]["net_tp"])
```

- methods 的 recall、fppi 和 empty.any_rate 均為比率。bins 支援 width、height、short 各自的 lt16、16_32、32_64、ge64，另列 fit640_short_lt16、count_ge20、near、small_crowd。影像等比例放入 640 正方形的投影分組一律共用，避免不同分辨率改變樣本歸屬。
- paired 下單一方法名表示相對 y7。名稱 A_vs_B 表示 A 減 B。每層列 rescued、lost、net_tp、delta_pp、ci95_pp、simultaneous_lower95_pp。百分點單位只用於 pp 欄位。無分母或未執行重抽時，相關估計為 null。
- cutoffs_mine.json 的 cutoffs.mine["0.1"] 是首個被排除的誤報分數。**只取 score > cut**，同分整組排除。null 表示保留全部有限分數。totals 是預期總數。這些是同一批預測的排序操作點，無法保證新串流達到相同誤報。

## 直接傳入 Python 陣列

```python
from experiments.selective.exploratory_eval import assess

result = assess.evaluate(
    {"base": pred0, "vote": pred1, "ours": pred2},
    gt,
    image_wh=wh,
    scene_ids=blocks,
    contrasts={"ours_vs_vote": ("vote", "ours")},
    fppi=(0.01, 0.1, 1.0),
    draws=2000,
    seed=24122317,
)
```

gt 各圖是 (N×4 xywh, N 個有效旗標)，wh 各圖是 (寬,高)，blocks 可以傳圖號映射或按 sorted(gt) 排序的場景組號。可選 pre_nms={方法名:抑制前候選} 需與輸出使用同一分數尺度。near_nms_compatible_rate 只標示有較高分且完全保留的相鄰真陽性、候選重疊且原目標未命中的情形，無前候選時不作歸因。WIDER 專用模式保留異常尺寸旗標並沿用原輸出同分順序。

完整重現與無資料合成測試可分別執行下列指令。

```sh
.venv/bin/python -m experiments.selective.exploratory_eval.wider --draws 4000 --filename wider_hard
.venv/bin/python -m experiments.selective.exploratory_eval.mechanism
.venv/bin/python -m experiments.selective.exploratory_eval.cutoffs
.venv/bin/python -m unittest experiments.selective.exploratory_eval.test_assess
```
