# 隔離確認與配對統計

[載入器](panels.py) · [統計](statistics.py) · [來源](../../../reports/selective/cohorts/README.md) · [平移重複性規則](../transport/policy.json) · [對比規則](../transport/contrast.json)

## 封存狀態

載入本模組不會讀取任何影像、清單、預測快取或評估成績。只有在獨立研究已預先鎖定後，研究控制器才能啟動確認。主測載入器與本載入器使用不同目錄，不提供回退至主樣本的途徑。

- 在讀取確認資料之前，程式先要求 `reports/selective/reserve/freeze.json` 已存在，且其頂層 `reserve` 為事前固定的保留集摘要。這個欄位是版本綁定，並不代替研究控制器對完整模型、收據、方法與檔案雜湊的驗證。研究控制器須在任何資料存取前完成自己的完整檢查。
- `panels.verify(check_images=False)` 會重新核對兩份資料鎖及十份主測、保留清單，確認同域 ID 無交集、檔案與解碼像素雜湊無交集。其內容受原始資料鎖約束。預設的 `panels.verify()` 還會重新讀取保留影像，檢查原始位元組、尺寸及解碼像素。它不打開主測照片。
- `panels.images(s)` 逐圖重驗後輸出 `(image_id, BGR)`，`panels.ground_truth(s)` 給出影像到像素左上角、寬高和有效旗標的對應。評估使用 `sorted(gt)` 的鍵序。兩者皆限定五個代號，拒絕主集路徑與其他分割。資料鎖或讀出版本變更需要停止驗證並紀錄原因，不應以同一批資料重作方法選擇。

## 一次配對和聚合

以下介面說明只供已取得授權且已鎖定的確認流程使用。原始 27 份權重及 yv2 補充權重各自使用相同的七個方法名。必須從各臂事前的權重變更紀錄給出 `refused` 布林值，不能用是否得分判定啟動。

```python
from experiments.selective.reserve import panels, statistics as st

# 研究控制器已先檢查研究鎖、全部模型權重及相關收據。
panels.verify()
results = {}
for i, s in enumerate(st.SPLITS):
    gt = panels.ground_truth(s)
    w = st.weights(len(gt), st.SEED + i)
    items, samples = {}, {}
    for key in keys:
        # outputs[arm][id] 為 N×5 float (x, y, w, h, score)，分數由高至低。
        # 控制項可另附。每個凍結主方法必須明示是否拒絕。
        outputs, refused = user_controller(key, s)
        items[key], samples[key] = st.pair(outputs, gt, w, refused)
    results[s] = st.summary(items, samples, main, families)
decision = st.decision(results, main)
```

`main` 是主實驗固定的 18 份 24G 內原始權重。控制器應核對它和原凍結清單完全相符。家族字典或函數 `families` 必須涵蓋所有輸入權重，包括另外的衍生和工程模型。方法名按 A 到 G 為 `cert`、`field`、`real`、`synthetic`、`photographic`、`contrast_field`、`contrast_real`。基準專用名為 `base`。遇到補充方法缺臂會按真實支持集合列出，不能把缺失填成拒絕。主組缺少任意主方法會拒絕計分。

`st.weights` 用 4,000 次影像重抽，附一列觀察值。面板固定順序為 ufdd、fddb、mask、oi、dark，建議使用規則種子 24122190 加面板索引。先在每個面板產生一次矩陣，所有模型與方法共用。應保留鍵序與權重矩陣摘要。若進行預先聲明的額外群組重抽，`st.grouped_weights(block_ids, seed)` 輸入當批圖片排序後的群組 ID，每次抽中同群圖片具有相同次數。絕不能重用主集本身的群組 ID。沒有相應群組時，維持影像重抽。

## 估計與可信度

- 在每個權重和臂上，分別由完整原始分數範圍建立 1,000 個分數桶。重抽樣固定這些桶，依每次被抽到的圖片重新累計有效真值框分母、命中及誤報。分數相同者一起計入。空圖上的偵測也計誤報，全域零個提案的 AP 為零。若當次抽樣不存在任何有效真值，AP 無定義，程序會明示中止。另輸出 `ap_all_scores` 作全相異分數的數值敏感度參考。
- 先逐圖配對，再在每個重抽版本內對同家族各權重等權，最後對所有有代表的家族等權。主要 `primary` 包含拒絕的零差值模型，並核對拒絕的輸出逐元素等於原版。即使某張圖的得分不變，也不從分母刪除。另列 `eligible_families`、`all_originals`、`prior20`、`new5`、`extra` 和完整 `models`。yv2 及 y5p 不參與主要計數。
- `active` 僅保留事前啟動的權重，以同一支持集重算基準和方法平均。全拒絕時為空值。此子組的家族組成可能不同，不得用它替代主要估計。另列實際輸出有所變動的模型數、權重平手與負向數、原始及家族均衡勝率、最差權重與最差家族。後兩者未必指向同一模型。這些都是描述性診斷。
- AP 使用 0 至 1 比例，`delta_pp`、`delta75_pp`、`gain` 和 `strict` 內差值與界均為百分點。`gain.ci95` 是單項 95% 百分位區間。主要單側判定依 A 到 C 共 15 項，D 與 E 共 10 項，F 與 G 另列 10 項探索性檢查。同時提供 D 到 G 共 20 項與全部七方法 35 項的更保守界。通過每個面板需校正下界嚴格大於零、過半家族正向、過半主權重啟動且平均 AP75 下降不超過一個百分點。
- `mc` 為有限重抽次數下的尾部分位數敏感度，採用二項次序統計量的約 95% 括區。0.05/35 的尾端在 4,000 次重抽裡期望僅有約 5.7 個樣本。括區跨零代表尾端可能對重抽種子敏感。它量測 Monte Carlo 精度，不能視為第二個模型效應信賴區間。不同面板若有相關性，Bonferroni 校正亦不假定面板獨立。

## 合成驗證

下列測試只建立人造影像、真值、分數、臨時鎖及統計表，不開啟研究資料。

```sh
.venv/bin/python -B -m unittest -q experiments.selective.reserve.test_panels experiments.selective.reserve.test_statistics
```
