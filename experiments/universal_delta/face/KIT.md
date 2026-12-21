# Project G｜通用 δ 實驗套件

此套件包含可直接使用的數值求解器、兩個不同的幾何介面，以及已校準的 28 份偵測器讀出層變換。沒有原始模型權重、使用者資料或影像。這是研究版，未保證任何新任務的準確率提升。

Python 3.12、NumPy 2.2.6、SciPy 1.18.1。ONNX 重建另需 onnx 1.24.0。解壓後可先以人造的輸入檢查通用求解器。

```sh
python3 example.py
python3 patch.py list
python3 patch.py apply original.onnx corrected.onnx
python3 patch.py verify original.onnx corrected.onnx
```

- `solver.moments(X,R)` 由每個情境的設計矩陣與希望輸出減去現有輸出的殘差產生二次模型。`solver.solve(H,G)` 回傳修正矩陣、各情境局部收益和對偶上下界。僅在明確輸入的有限二次模型範圍內有效。
- `trust.solve` 可額外限制其他二次損失。若用於非線性模型，須再對真實算子輸出核對，保留獨立樣本驗證。
- `compress.build` 示範通道移除後如何用完整層的輸出還原窄層。依賴原模型的回應。
- `patch.py` 只接受清單中雜湊完全相符的原始單檔 ONNX，核對後輸出新的檔案。已校準變換用過 WIDER 訓練集的外部參照標註與無標註照片，不能推論純權重自適應。重建時不需網路、其他神經網路或照片。對未知版本或不同浮點環境可能拒絕。
- `xywh.py` 可對已解碼的原始像素框執行常數校正。取 `rules.json` 中 `models[key].post.constant4[0]` 或 `models[key].post.worst4[0]` 傳給 `xywh.apply`。這兩種方法用在原版 NMS 之後，不能再疊到已修改的圖上。套件未包含舊版 `xywh.load_delta` 所需的獨立校準報表。
- 還原偵測模型應沿用來源版本的解碼和前處理。本研究使用單次置中 640 輸入、0.05 分數篩選、0.4 NMS、每圖最多 750 個輸出。不同來源的訓練集、授權、可用範圍各異。請遵照原模型和資料集條件。

## 對既有 PyTorch 模型求 δ

`python3 example_torch.py` 示範修改兩個卷積層的權重，並以刻意矛盾的參照驗證拒絕機制。這項選用功能已在本機 PyTorch 2.16.0 測試。原始參數名、形狀與整個推論流程維持不變。

```python
from torch_delta import Linearization, Scenario

# 參數名稱取自 dict(model.named_parameters())，參照輸出與 select 的結果同形。
fit = [Scenario((x,), y_reference) for x, y_reference in paired_batches]
check = [Scenario((x_check,), y_check_reference)]
chart = Linearization(model, fit, ["block.0.weight"], rank=8, damping=0.01)
result = chart.solve("joint", witness=check, max_relative=0.2)
baseline = chart.solve("mean", witness=check, max_relative=0.2)
new_model = result.model
print(result.accepted, result.audit)
```

- 取得參照輸出需要可用的教師模型、可靠的外部訊號或已知輸入輸出關係。所有參照都帶同一種偏移時，僅靠它們的共識不能識別偏移。
- 支援能被複製、評估時輸出確定且不改動狀態、可用 PyTorch 正向與反向自動微分的模組。選取可重寫的 FP32 或 FP64 參數，須同裝置同精度。多輸出可指定 `select=lambda result: result[0]`。應在 `torch.inference_mode()` 外面建構。
- `rank` 限制方向數。先取各組梯度，再用合併的 Gauss–Newton 矩陣向量乘積擴張。建構時計算量和記憶體會隨參數、輸出、視角及秩增加。可在局部子網路使用。
- `audit["local"]` 描述未裁剪、未縮步的局部二次問題。之後檢查模型的真實輸出，獨立核對樣本只做最後一次否決。若拒絕，`model` 是原始模型的評估模式副本。這不保證測試時準確率。
- `subsets.Domain.data(X, R, keep=0.85, budget=0.05)` 和 `subsets.solve` 額外保護線性重構。每筆資料可含多個位置。指定保留比例後，核對保留足夠多範例的任意子集。界限只涵蓋已觀測的二次式，且應在最終精度再次核對。用 `example.py` 測試數值解時不需安裝 PyTorch。

## 未知共同偏差及不連續的 AP

- `ambiguity.critical(M, G)` 會給出能消掉所有共同收益的梯度誤差半徑上下界與反例。已知誤差上限時可用 `ambiguity.solve(H, G, M, radius)`。只有對真實目標的誤差約束成立時，這個偏差模型才有意義。教師全體一致不能證明它們共同正確。
- `ambiguity.response_radius(reference, original, candidate)` 由實際輸出算出平方誤差改善能容忍的目標擾動，並給出剛好打平的擾動。使用向量歐氏範數或矩陣 Frobenius 範數。
- `prior.moment(kernel, mean, scale, "hardswish")` 利用權重方向和已知的統計量建立通道二階矩的近似模型，可搭配 `prior.projection` 評估通道移除。濾波器逐列展平。高斯輸入及空間平均的假設不一定適用於其他模型。
- `python3 example_ranking.py` 演示出現配對跳變時的單軸求解。每張照片傳入按分數降序的 N×5 框（左上角、寬高、分數），標註含 M×4 框和 M×3 有效旗標。完全沒有標註框的影像按 WIDER 實作略過。可信範圍由使用者指定，方向為標註在原圖像素中的共同平移。固定 NMS 後的框和分數，一次僅分析一軸，不能把兩個單軸界限當成二維保證。
- 26 個主要偵測器與 2 個額外 17 分箱 YOLOv6 模型的結果分開報告。兩個較大型號使用相同求解設定，權重來源可由研究報告核對。所有變更都固定於原始的 640 輸入設定。
