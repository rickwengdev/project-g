# CVRM 第二輪實驗進度

這份快照保存評估規則、資料準備及訓練程式。已用本機預測逐一核對 995 組實驗的測試筆數和答對數，詳見[評估彙總](../../reports/phase2/transfer.json)。資料集大小及類別數見[彙總清單](../../reports/phase2/datasets.json)。

- [實驗規則](protocol.json)在訓練前寫入版本控制，未經獨立預註冊。主比較使用 15 個新資料集、5 個配對種子，先在各資料集平均，再比較從固定各半開始學習的門控與固定各半的正確率差。
- 主實驗沿用資料來源的訓練和測試切分，神經模型使用訓練集統計量做標準化。模型寬度、移除部分機制的對照、Mamba 及先前五個任務的補測屬探索性分析。
- 使用 Python 3.12，在專案根目錄安裝原有的 `requirements.lock` 與 `experiments/cvrm/requirements.lock`。Mamba 對照另需 `mambapy==1.2.0`，使用純 PyTorch 的單一模組。MiniRocket 使用獨立環境安裝 [aeon.lock](aeon.lock)，以原始長度的訊號運算。
- 執行 `python -m experiments.phase2.data` 會下載並核驗[來源檔案](sources.json)。用 `python -m experiments.phase2.study --seed 137` 先跑一組。完整種子清單見實驗規則。原始資料、權重及逐筆預測僅留在本機。

995 組包括 15 個資料集的 750 組神經模型、90 組額外寬度、75 組 Mamba、75 組 MiniRocket 和 5 組 FordA 的 MiniRocket 補測。主要比較中，新門控相較固定各半的平均正確率差為 −0.056 個百分點，資料集重抽樣的 95% 區間為 −0.202 至 +0.095 個百分點，目前尚無穩定提升的證據。其餘補測另行整理。
