# 美團 YOLOv6-M/L 獨立擴充與可驗證拒絕

**結論**　原始 640 模型加入了兩個較重的單骨幹對照。M 的三種方法都拒絕修改。L 只有純權重方法接受步幅 32 的水平與垂直修正。L 的 320 張無標註訓練圖中，達到 0.05 門檻的 42,025 個提案只有 74 個因修正移動。因此軸通過率會高估這項修正對實際提案的影響，尤其是小臉。此結果不代表精度已提升。

這是先前 27 權重之外的增補，保留原有凍結名單。其後的多解析度與瓦片探索採用未修改的原始權重，另看[原始抽樣與視角規則](views_plan.json)、[額外極小臉樣本](tiny_plan.json)及[低分尾部消融設計](tail_design.json)。後兩組是看到首批樣本高度集中後新增的條件式檢查，不屬於獨立盲測。

## 來源和適用範圍

[美團官方 0.3.1 釋出](https://github.com/meituan/YOLOv6/releases/tag/0.3.1)提供 [M ONNX](https://github.com/meituan/YOLOv6/releases/download/0.3.1/yolov6m_face.onnx) 與 [L ONNX](https://github.com/meituan/YOLOv6/releases/download/0.3.1/yolov6l_face.onnx)。[作者說明](https://github.com/meituan/YOLOv6/blob/c6fe32b4025efac354f1895f9c8b628d2d074df9/README.md#L20-L37)記載從 COCO 權重微調 300 輪，未使用蒸餾。作者提供的 640 表中 M 的 Easy、Medium、Hard 為 97.0 / 95.3 / 86.3%，L 為 97.2 / 95.9 / 87.5%。[推論範例](https://github.com/meituan/YOLOv6/blob/c6fe32b4025efac354f1895f9c8b628d2d074df9/README.md#L83-L98)使用 0.02 分數門檻。這些作者數字不能當作本機 0.05 協定的實測值。

- [訓練 YAML](https://github.com/meituan/YOLOv6/blob/c6fe32b4025efac354f1895f9c8b628d2d074df9/data/WIDER_FACE.yaml#L1-L3)分列 12,880 張 train 和 3,226 張 val。只對照作者[標註包](https://github.com/meituan/YOLOv6/releases/download/0.3.1/widerface_label_yoloformat.tar.gz)和 WIDER 影像壓縮檔的目錄，訓練標註的 12,880 個檔名與 WIDER_train 逐一一致，和 WIDER_val 檔名交集為零。作者另附的 3,226 份驗證標註使用數字命名。詳細摘要見[檔名稽核](origin.json)。
- [既有內容查核](../../single/splits.json)顯示官方 train 與 val 有一張內容重複。公開訓練配方與檔名不足以保證實際訓練資料完全無重疊，也不能排除選模曾使用驗證集。兩個版本屬於同一系列，不能視為兩次獨立隨機重訓。
- [原始碼授權條款](https://github.com/meituan/YOLOv6/blob/c6fe32b4025efac354f1895f9c8b628d2d074df9/LICENSE)與[研究資料使用規範](https://shuoyang1213.me/WIDERFACE/)應分開核對。研究程式與彙總表不包含發布模型、影像、標註、逐圖預測或雲端封包。

## 原生幾何、算量與數值驗收

[M 設定](https://github.com/meituan/YOLOv6/blob/c6fe32b4025efac354f1895f9c8b628d2d074df9/configs/yolov6m_finetune.py#L7-L34)、[L 設定](https://github.com/meituan/YOLOv6/blob/c6fe32b4025efac354f1895f9c8b628d2d074df9/configs/yolov6l_finetune.py#L7-L34)和[頭部實作](https://github.com/meituan/YOLOv6/blob/c6fe32b4025efac354f1895f9c8b628d2d074df9/yolov6/models/effidehead.py#L96-L141)採用一個 CSPBepBackbone 及步幅 8、16、32 的 17-bin DFL。每層前 68 通道為四邊距的 0 至 16 分箱，另 10 通道為關鍵點。已直接驗證 ONNX 內部投影向量、網格、浮點類型、步幅常數及所有原始輸出。

| 模型 | 節點 | Conv | ConvTranspose | 一般卷積 MAC | 轉置卷積 MAC | 單張 640 合計 MAC |
|---|---:|---:|---:|---:|---:|---:|
| M | 377 | 121 | 2 | 34,824,379,200 | 117,964,800 | 34,942,344,000 |
| L | 588 | 151 | 2 | 78,780,884,800 | 209,715,200 | 78,990,600,000 |

以獨立 Shape 探針核對所有實際輸入、卷積核和輸出形狀。數字不含 SiLU、Softmax、資料搬移、外部解碼及 NMS。修正寫回原有 1×1 卷積，未增加部署節點、改變形狀或動到關鍵點。訓練時使用的 16-bin 算法基底已用同一合成先驗與隨機種子擴為 17-bin，並在 16-bin 退化對照重現既有係數。這是自研算子的相同形式延伸，沒有將前一版參數截斷或補零。

| 後端 | M 回放對部署最大框差 | L 回放對部署最大框差 | 兩模型最大分數差 |
|---|---:|---:|---:|
| [ONNX Runtime CPU](verify_cpu.json) | 0.000244 px | 0.000122 px | 7.153e-7 |
| [Core ML ALL + CPU fallback](verify_coreml.json) | 0.000183 px | 0.000183 px | 7.153e-7 |

上述是非零幾何與分數測試參數在四張合成輸入上的數值差。每個後端、每份模型均重建 33,600 個原始框與五點位置。環境為 macOS 27.2.1 arm64、Core ML framework 3600.25.2、ONNX Runtime 1.32.0、ONNX 1.24.0、OpenCV 4.14.0。CPU 直接使用官方原圖。Core ML 需要將記憶體副本的單一保留名稱 tensor 改名，原始 ONNX 和折疊輸出均維持原名。CPU 對兩版改名前後輸出逐位元比對通過。第一次沙盒內 Core ML 建立模型時發生錯誤 -6，經核准在本機重跑後兩個模型都通過。

## 三臂拒絕與封存

[事前設計](design.json)綁定原版演算法、響應集及程式摘要。[封存檔](freeze.json)的 SHA-256 為 `aed5bce87fd1ce4bd4654b5e53433f9de9bcf37347aa00cb05c03e3195b0ff17`。不得依公開評分改選修正。

| 權重 | A　純權重區間 | B　384 組解析場 | C　320 張無標註訓練照片 |
|---|---|---|---|
| M | [0/6 軸](decisions/m6m_cert.json) | [全拒](decisions/m6m_field.json) | [全拒](decisions/m6m_real.json) |
| L | [2/6 軸](decisions/m6l_cert.json) | [全拒](decisions/m6l_field.json) | [全拒](decisions/m6l_real.json) |

A 在共同頭部輸入處評估定義好的非負常量場，依原始三個方向指數與兩種置信水準共六個參考點，對 17 個 logits 的區間逐邊包絡。M 各層只覆蓋 5、2、2 個參考點，L 各層覆蓋 5、4、6 個。L 的最粗層通過，中心位移為原框寬的 −1.07183% 和高的 −1.39766%。對指定參考集合的最壞正規化風險降幅下界分別為 0.00011739、0.00043219。界限不適用於未知真實標註、全域置信排序或 AP。

B 和 C 都引用原來八組參照，排除整個 YOLOv6 家族。五個目標模型相關函式用抽象語法樹逐項核對，不更動原研究程式。對照包含至少四位互相最佳匹配、依影像分開擬合和見證、逐一抽去參照、固定容忍區間和對抗式重加權。兩模型所有控制都因有效影像數不足或沒有足夠正下界而拒絕。

[作用範圍檢查](coverage.json)顯示 L 的已接受修正在 134,636 個合成提案中改變 227 個，在 42,025 個訓練照片提案中改變 74 個，所有分數一致。原來前六張照片的驗收未必觸發最粗層，因此另外對首四張確實觸發修正的解析場，直接比對實體折疊圖與回放。共 13 個活動提案，框差上限 0.000092 px，分數差為 0。另有 [11 個回歸測試](unit_tests.json)，涵蓋獨立二分重驗區間極值、證書竄改、解碼、形狀變化、翻轉及 NMS。

[公開複驗包摘要](packet.json)安排三張實體圖，包含 M 原圖、L 原圖、L 的 A 修正圖。五個拒絕臂只能複用相同 SHA 的新原圖結果。此處只有工作包與合成驗收，尚未據此宣稱新的 WIDER 驗證或測試成績。操作方式見[執行說明](../../../experiments/selective/heavy/README.md)。
