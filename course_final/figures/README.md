# 報告數據的圖檔

共 31 張 PNG，寬 2,400 像素、白底，可以直接貼進文件或投影片。前 28 張是數據圖，由 `course_final/figures.py` 讀結果檔畫出；最後 3 張是結構圖。重新產生：

```bash
.venv/bin/python course_final/figures.py
```

## 01　六視角融合在兩份資料上的影響都最大

人臉偵測 CNN 上五種方式對 AP50 的影響，單位是百分點。資料：reports/course/cnn_v2/ 的 *_eval.json、long/eval.json、consensus/。WIDER Hard 用分組 AP，FDDB 用統一計分。前三項在第 16 輪比較，融合與第 112 輪的單一模型比較。CNN 每組設定只訓練一個隨機種子，沒有誤差範圍。

![六視角融合在兩份資料上的影響都最大](01_overview.png)

## 02　人臉偵測 CNN 用到的五份資料

影像數與人臉數，兩欄各自的刻度都從 0 開始。資料：reports/course/cnn_v2/ 的評估結果檔與 long/calibration.json；WIDER 訓練的張數與框數見 COURSE.md。FDDB 有 852 張參與過選門檻。

![人臉偵測 CNN 用到的五份資料](02_data_counts.png)

## 03　WIDER 多半是小臉，FDDB 幾乎都是大臉

各資料的人臉依短邊分組的比例，以 640 像素的輸入計算。資料：reports/course/cnn_v2/ 的 full_eval.json 與 consensus/independent.json。FDDB 不到 10 像素的只有 1 張。

![WIDER 多半是小臉，FDDB 幾乎都是大臉](03_face_sizes.png)

## 04　沒有任何一組設定在五個指標上全部最好

第 16 輪的 AP（%），每次只拿掉一個東西。每欄各自的刻度都從 0 開始。資料：reports/course/cnn_v2/ 的四個 *_eval.json。Easy 與 Hard 是 WIDER 的分組 AP。CNN 每組設定只訓練一個隨機種子，沒有誤差範圍。

![沒有任何一組設定在五個指標上全部最好](04_ablation.png)

## 05　FPN 多找到小臉，少找到大臉

WIDER 驗證集在門檻 0.50 找到的臉，依短邊分組。資料：reports/course/cnn_v2/no_fpn_eval.json 與 full_eval.json，第 16 輪。CNN 每組設定只訓練一個隨機種子，沒有誤差範圍。

![FPN 多找到小臉，少找到大臉](05_fpn_face_size.png)

## 06　有 FPN 的版本，訓練損失一直比較低

前 16 輪每一輪的平均訓練損失；兩組的損失函數與資料相同，可以直接比較。資料：reports/course/cnn_v2/full.json 與 no_fpn.json。縱軸從 1 開始。換損失或拿掉 Mosaic 的兩組，損失的定義或資料不同，不放在一起比。

![有 FPN 的版本，訓練損失一直比較低](06_fpn_training_loss.png)

## 07　訓練損失降到 0.951，FDDB 的 AP50 卻少了 6.52 點

完整模型 112 輪的平均訓練損失，以及第 16 輪與第 112 輪的 AP50。資料：reports/course/cnn_v2/full.json、long/training.json 與評估結果檔。縱軸從 0.5 開始。訓練時沒有記錄每一輪的驗證成績。

![訓練損失降到 0.951，FDDB 的 AP50 卻少了 6.52 點](07_training_curve.png)

## 08　多訓練 96 輪：WIDER 三組都進步，FDDB 退步

第 16 輪與第 112 輪的 AP（%）。資料：reports/course/cnn_v2/full_eval.json 與 long/eval.json。WIDER 用分組 AP，FDDB 用統一計分。CNN 每組設定只訓練一個隨機種子，沒有誤差範圍。

![多訓練 96 輪：WIDER 三組都進步，FDDB 退步](08_epochs_ap.png)

## 09　多訓練之後找到更多臉，也多了誤報

門檻固定 0.50，第 16 輪與第 112 輪。資料：reports/course/cnn_v2/full_eval.json 與 long/eval.json，統一計分。CNN 每組設定只訓練一個隨機種子，沒有誤差範圍。

![多訓練之後找到更多臉，也多了誤報](09_epochs_errors.png)

## 10　第二代在 WIDER Hard 上進步最多

兩代人臉偵測 CNN 的 AP50（%）。資料：reports/course/cnn/eval.json 與 reports/course/cnn_v2/。兩代同時改了解析度、預測頭、損失、輸入、增強和批次大小，不是單一因素的對照。

![第二代在 WIDER Hard 上進步最多](10_generations.png)

## 11　六視角融合在三份資料上的 AP50 都上升

單一模型（第 112 輪）與六視角融合的 AP（%）。資料：reports/course/cnn_v2/long/eval.json 與 consensus/。融合同時改了候選下限、候選數和門檻，是整套設定的比較。COCO 的臉框畫法不同，AP75 不到 1%。

![六視角融合在三份資料上的 AP50 都上升](11_fusion_ap.png)

## 12　融合之後找到更多臉，誤報也變少

單一模型的門檻是 0.50，融合的門檻是 0.491。資料：reports/course/cnn_v2/long/eval.json 與 consensus/，統一計分。COCO 的標註沒有涵蓋每一張臉，未配對的框不全是誤報。

![融合之後找到更多臉，誤報也變少](12_fusion_errors.png)

## 13　融合的代價：推論時間變成 7 倍

單張影像的推論時間（毫秒）。資料：reports/course/cnn_v2/consensus/latency.json。NVIDIA GeForce RTX 4080，100 張，不含讀檔和後續的比對。

![融合的代價：推論時間變成 7 倍](13_fusion_latency.png)

## 14　門檻調高，精確率上升、召回率下降

第 112 輪的權重在 WIDER 保留集（192 張）上的成績（%）。資料：reports/course/cnn_v2/long/calibration.json。選法：精確率至少 75% 的門檻中，取 F2 最高的。

![門檻調高，精確率上升、召回率下降](14_threshold_curve.png)

## 15　門檻從 0.50 調到 0.52：誤報變少，漏掉的臉變多

第 112 輪的權重。每欄各自的刻度都從 0 開始。資料：reports/course/cnn_v2/long/eval.json，統一計分。調門檻不改變 AP。

![門檻從 0.50 調到 0.52：誤報變少，漏掉的臉變多](15_threshold_effect.png)

## 16　近照：把圖縮小再補邊，命中率變高

FDDB 裁切出的 2,679 張近照的命中率（%）。資料：reports/course/cnn_v2/long/eval.json 與 long/portrait.json。只有第 112 輪那一對的門檻相同。多尺度的規則是在這批照片上試出來的。

![近照：把圖縮小再補邊，命中率變高](16_closeup_fddb.png)

## 17　換到獨立資料，多尺度近照的結果沒有那麼穩

COCO-WholeBody 近照的命中率（%）。資料：reports/course/cnn_v2/consensus/independent.json。未裁切的大臉只有 51 張，分不出是不是真的退步。

![換到獨立資料，多尺度近照的結果沒有那麼穩](17_closeup_coco.png)

## 18　不重新訓練，就能修回大部分的損失

剪枝後各種修復做法的正確率（%）；右欄是預測與原網路一致的比例。資料：reports/operator_routes/repair_audit/result.json。24 個時序分類任務、144 個網路、288 次裁切的平均。

![不重新訓練，就能修回大部分的損失](18_repair_accuracy.png)

## 19　四種修復做法裡，只有蒸餾勝過「最小平方加截距」

各做法減去「最小平方加截距」的正確率差（百分點）與 95% 區間。資料：reports/operator_routes/repair_audit/result.json。24 個時序分類任務、144 個網路、288 次裁切的平均。區間來自 10,000 次任務重抽。

![四種修復做法裡，只有蒸餾勝過「最小平方加截距」](19_repair_differences.png)

## 20　蒸餾多出來的部分，幾乎都來自裁混合層

正確率相對於未裁切的差（百分點），依網路與裁切位置分組。資料：course_final/repair_where.json，由 288 次裁切的原始紀錄彙整。方括號是 95% 區間；點重疊時蒸餾在最上面。這個分組是看過總結果之後才加做的，只能當線索。

![蒸餾多出來的部分，幾乎都來自裁混合層](20_repair_where.png)

## 21　24 個任務中有 22 個，最小平方加截距比直接裁切好

每個任務的正確率相對於未裁切的差（百分點），依直接裁切的損失排序。資料：reports/operator_routes/repair_audit/per_task.csv。每個任務對兩種網路、三個種子與兩個裁切位置取平均；點重疊時蒸餾在最上面。

![24 個任務中有 22 個，最小平方加截距比直接裁切好](21_repair_by_task.png)

## 22　留下一半以上的通道時，各種修復幾乎沒有差別

卷積網路的前饋層原有 48 個通道，改變留下的數量，128 筆校準輸入。資料：course_final/ablation_result.json，24 個任務、2 個種子。看過主要結果後加做的探索。

![留下一半以上的通道時，各種修復幾乎沒有差別](22_ablation_keep.png)

## 23　校準輸入只有 8 筆時，截距讓輸出誤差少一半以上

同一層留 12 個通道，改變校準輸入的筆數。資料：course_final/ablation_result.json，24 個任務、2 個種子。直接裁切沒有畫出，它的 KL 散度是 0.12 到 0.15。看過主要結果後加做的探索。

![校準輸入只有 8 筆時，截距讓輸出誤差少一半以上](23_ablation_calibration.png)

## 24　只有逐通道卷積穩定勝過不混合

各混合層減去「不混合」（69.82%）的正確率差（百分點）與 95% 區間。資料：reports/operator_routes/interchange/where.json。44 個任務、每種 5 個種子，共 1,100 個網路；區間來自 20,000 次任務重抽。

![只有逐通道卷積穩定勝過不混合](24_mixers.png)

## 25　自注意力在訓練樣本少的任務上落後最多

各混合層減去「不混合」的正確率差（百分點）與 95% 區間，兩種分法各自涵蓋全部 44 個任務。資料：reports/operator_routes/interchange/where.json。事後的分組，每組任務不多，只能當線索。

![自注意力在訓練樣本少的任務上落後最多](25_mixers_by_group.png)

## 26　多訓練幾個種子來投票，比換混合層有用

多數決投票的正確率（%）。資料：reports/operator_routes/interchange/confirm.json。44 個任務等權；第二列是五種混合層的平均。

![多訓練幾個種子來投票，比換混合層有用](26_voting.png)

## 27　示範程式的輸出

demo.py 用 4 個任務、3 個種子訓練 36 個小網路的平均正確率（%）。資料：course_final/demo_result.json。這是現場示範用的縮小版，數字和完整實驗不同。

![示範程式的輸出](27_demo.png)

## 28　用 16 張照片校準框的畫法，AP75 從 19.3% 升到 64.8%

現成的人臉偵測器在四個資料來源上的平均 AP（%），不含 FDDB 與 COCO。資料：reports/box_convention/README.md。這是另一項分析，還沒有用在本報告的 CNN 上。橫軸不是等比例。

![用 16 張照片校準框的畫法，AP75 從 19.3% 升到 64.8%](28_box_convention.png)

## 29　三個尺度各自預測，FPN 把深層特徵往淺層送

人臉偵測 CNN 的結構。FPN 是圖中兩個向上的箭頭，不增加任何參數；消融實驗拿掉的就是它們。程式：cnn2.py 的 Detector。每格的 5 個數字是人臉分數、中心偏移兩個、對數寬與對數高。合計 8,400 格，499,615 個參數。

![三個尺度各自預測，FPN 把深層特徵往淺層送](29_detector_structure.png)

## 30　多個視角都看到的框，才拿得到高分

六視角融合的流程。兩份權重各看原圖與翻轉，第 112 輪的權重再看縮小一半的圖；共六次推論，不必重新訓練。程式：consensus.py 的 fusion，門檻見 reports/course/cnn_v2/consensus/policy.json。

![多個視角都看到的框，才拿得到高分](30_fusion_flow.png)

## 31　剪枝和混合層比較，動的都是中間兩層

小型時序分類網路的結構，以及兩個實驗各自改動的位置。程式：結構同 course_final/demo.py 的 Net；完整實驗用 24 個任務（剪枝）與 44 個任務（混合層）。

![剪枝和混合層比較，動的都是中間兩層](31_small_network_structure.png)
