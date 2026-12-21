# Project G | 固定 640 座標修正版

這個套件只處理 26 個清單內的原始 ONNX。原始權重、照片和任何身分資料都不隨附。使用前請遵守所用模型與資料集授權。需要 Python 3.12、NumPy、SciPy、ONNX、OpenCV 與 ONNX Runtime。現有評估使用單次 640 × 640 前向。

```sh
python3 coordinate.py list
python3 coordinate.py apply original.onnx adjusted.onnx
python3 coordinate.py verify original.onnx adjusted.onnx
```

**請使用配套的解碼函式。** 各模型有不同的實現方式。部分網路只需更換解碼用的先驗框，此時 ONNX 仍與原檔相同。部分版本改動圖內座標表，或同時調整線性讀出和原本扣除的補邊位置。所有變更都使用預先校準係數。未增加網路運算節點，可能增加靜態表格大小。只支援這裡列出的 640 輸入尺寸。不要把其他校正再疊上去。

```python
import cv2
import onnxruntime as ort
from coordinate import inputs, boxes

# key 用 apply 回報的 model 欄位
key = "yolo8n"
net = ort.InferenceSession("adjusted.onnx", providers=["CPUExecutionProvider"])
image = cv2.imread("scene.jpg")
blob, geometry = inputs(key, image)
output = net.run(None, {net.get_inputs()[0].name: blob})
rows = boxes(key, output, geometry)
# rows 每列依序為原始影像上的 x, y, width, height, score
```

輸出尚未做非極大值抑制。研究協定固定分數嚴格大於 0.05、最多 5,000 個候選、IoU 門檻 0.4 和最多 750 個結果。要完全重現排序與同分處理，請使用 Project G 內建的 `--variant delta-grid`。不要把修正後的 geometry 餵回前處理。

WIDER 是校準來源。跨框定義或不同領域使用前，應先與原版配對驗收。沒有純權重、未知資料集一定改善或實測等延遲的保證。
