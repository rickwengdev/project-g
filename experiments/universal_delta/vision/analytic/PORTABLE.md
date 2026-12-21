# Project G | 從權重修復已裁切的影像模型

這是離線研究工具。使用 torchvision 的 FP32 影像分類器，把一處隱藏層或通道寬度縮減一半，並修正下一個仿射映射。保留 1,000 個原始輸出類別。無需影像、額外教師或標註就能產生壓縮檔。重建時需要原始模型，部署時只需壓縮檔和相容的 torchvision。ZIP 不含任何預訓練權重。

支援 Python 3.12、NumPy、SciPy、PyTorch 和 torchvision。請使用相互相容的 PyTorch 和 torchvision 版本。只讀取你信任的檔案。命令列對原始模型使用完整 SHA-256 白名單，權重來源與雜湊收錄在 `sources.json`。請遵守來源模型與資料集各自的使用條件。

```sh
python3 compress.py list
python3 compress.py compress mobilenet_v3_large-5c1a4163.pth narrow.pth --method analytic
```

```python
import torch
from compress import load, shrink

model = load("narrow.pth")
with torch.no_grad():
    logits = model(torch.zeros(1, 3, 224, 224))

# 若已有支援的 FP32 模型實例，可以直接建立窄模型。
# 在程式中請將 original 換成原始模型物件。
# reduced, audit = shrink(original.eval(), "mobilenet_v3_large", "analytic")
```

- `naive` 只裁切。所有版本使用固定的保留名單，依正規化尺度與後續讀出權重範數排序。ConvNeXt 以合併 LayerNorm 後的濾波器範數估計尺度。
- `linear`、`quadratic`、`analytic` 以正交 Hermite 多項式的 1、2、8 階近似估計激活的二階矩。池化時假設空間位置彼此獨立。這是可檢驗的先驗，不保證符合真實分布。
- `udfc` 和 `udfc_ridge` 按 [Bai 等人，ICCV 2023](https://arxiv.org/abs/2308.07209) 的線性重建式在固定通道名單下實作。前者對秩虧矩陣採最小範數解，後者加相對阻尼 0.001。ConvNeXt 沒有 BN，這兩項屬仿射延伸。
- `mean`、`joint`、`uncertain` 在多種矩假設下求解。只有這些局部二次問題有相應的數值界限。
- `directed` 用分類器的敏感方向調整先驗。`half` 把該結果與線性重建各取一半。`naive_half` 和 `quadratic_half` 分別用一般八階及二階結果做對照。

剪掉局部一半通道不等於整個網路加速一倍。它通常會損失精度。原始模型維持不變，新檔案若已存在，命令會拒絕寫入。這裡沒有自動選模與部署功能。建議在自身來源和任務上做獨立驗收。
