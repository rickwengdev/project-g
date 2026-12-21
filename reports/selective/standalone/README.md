# Face Cert　純權重人臉偵測框校正

只需一份原始 ONNX、相符的架構代號與 [face-cert.pyz](face-cert.pyz)。工具會從這份權重計算校正提議，逐軸驗證能否降低指定合成特徵集合的定位誤差。所有方向都拒絕時，輸出與原始檔案逐位元組相同。若架構、檔案或證書驗證失敗，程序回傳非零狀態，不會輸出可用的校正模型。

本工具只調整**人臉偵測框的中心位置**。它不辨識身分或年齡，不接收圖片、視訊、標註或參考模型。它也不進行照片上的 AP 驗收。

## 快速使用

以 Python 3.12 執行。已具備 [指定套件](requirements.txt) 時，直接在工具所在目錄輸入下列命令。將 `original.onnx` 換成自己的原始模型。輸出請選擇尚不存在的新檔。

```sh
python -I face-cert.pyz list
python -I face-cert.pyz run original.onnx --arch scrfd --out calibrated.onnx
python -I face-cert.pyz verify original.onnx --arch scrfd --out calibrated.onnx
```

`run` 成功會產生兩個檔案。

| 檔案 | 用途 |
|---|---|
| `calibrated.onnx` | 推論直接使用這一份，沿用原本的前處理、後處理與輸出定義 |
| `calibrated.onnx.face-cert.json` | 原始與輸出 SHA-256、程式版本、架構、變更張量名稱、原始提議及每個接受或拒絕的理由 |

`verify` 需保留原始模型。它會重新計算提議、數值證據和角點下界，重做折疊，再比對模型內容與相鄰證書。驗證只讀取使用者提供的原始模型，以及待核對的輸出與證書，不使用任何其他參考權重。

終端顯示單行 JSON。`decision` 為 `update` 時，至少有一個方向獲准。`keep` 表示完全保留原檔，這也是成功結果。`expanded_axes` 是三個尺度展開後的水平與垂直方向數，包含共用讀出的重複方向。`changed_tensors` 是實際變更的張量數。成功狀態碼為 0，架構不符、檔案損壞、重複套用或證書不一致等錯誤會回傳 2。

**請把 ONNX 與相鄰證書一起保存或移動。** 若模型改名為 `new.onnx`，證書也應改為 `new.onnx.face-cert.json`。模型本身不加標記，以維持原編譯器的位元組結果。重複套用時，只要找到相鄰證書就會核對輸出摘要並拒絕執行。若檔案遺失、被單獨移動或更名，程式無法僅憑權重保證識別先前的校正。已保留原檔的輸出同樣適用。需要重做時，從未經處理的原始檔開始。

## 先看證書，再決定是否寫出模型

```sh
python -I face-cert.pyz issue original.onnx --arch yolo11 --receipt proposal.json
python -I face-cert.pyz verify original.onnx --arch yolo11 --receipt proposal.json
python -I face-cert.pyz apply original.onnx --arch yolo11 --receipt proposal.json --out checked.onnx
python -I face-cert.pyz verify original.onnx --arch yolo11 --out checked.onnx
```

`issue` 只寫 JSON，會在記憶體中產生預期輸出以取得其摘要。`verify --receipt` 單獨核對證書，搭配 `--out` 則連同輸出模型逐位元組核對。`apply` 只會寫出與證書完整一致的結果。若先把證書命名為未來輸出的 `checked.onnx.face-cert.json`，`apply` 可以直接沿用。原始輸入旁的同名證書路徑則保留給重複處理檢查。

證書中的 `certificate.groups` 列出每組共用權重與 x、y 兩方向的 `accepted`、`reason`、`step` 及候選試驗 `trials`。`certificate.theta` 每列依次是水平位移、垂直位移、寬度、高度與分數參數。後三項固定為零。前兩項是相對原邊長的投影參數。非線性解碼後的實際幾何變化由各試驗區間記錄。

| 常見原因 | 解讀 |
|---|---|
| `positive_worst_case_decrease` | 在指定假設下找到最壞情況仍有足夠改善的候選 |
| `insufficient_worst_case_decrease` | 風險下降下界不足，該軸不改 |
| `reference_not_covered` | 部分必要的參考回應未獲驗證，該軸不改 |
| `no_defined_geometry` | 找不到有效的參考幾何 |
| `zero_center_proposal` | 原始估計已接近零 |

證書供持有可信原始模型及可信工具的使用者重算。任何人都能為別的原始模型產生新證書。這項核對不提供簽發者身分、訓練來源或遠端傳送方的數位簽章。若程式或數值後端不同，浮點數末位可能改變而驗證失敗。請先確認工具及環境版本，再從同一份可信原始模型重新簽出，保留舊結果供追溯。

## 支援範圍

`--arch` 可使用左欄架構，或指定右欄的精確布局代號以進一步限制型號。大小寫不影響比對。架構代號只選擇解碼定義，程式仍會核對實際 ONNX 結構，不依檔名判定。

| 架構 | 已納入的原始布局 |
|---|---|
| `scrfd` | `scrfd05`、`scrfd05plain`、`scrfd1g`、`scrfd25`、`scrfd10`、`scrfd34`、`scrfd34plain`，另有 Yakhyo 的 `ys05`、`ys25`、`ys10` |
| `yolov5` | `y5n`、`y5s`、`yolo5m`、`y5p` |
| `yolov6` | Meituan 的 `m6n`、`m6s` |
| `yolov7` | `y7s`、`y7` |
| `yolov8` | `yolo8n` |
| `yolo11` | `yolo11n`、`yolo11s`、`yolo11m` |
| `yolo12` | `yolo12s`、`yolo12m`、`yolo12l` |
| `yunet` | `yunet` |
| `retinaface` | `retina50` |
| `yv2` | YOLO-FaceV2 的 4、8、16 步幅版。`clean` 是相同拓撲的別名，無法證明訓練過程 |
| `slim1` | 專案的 YOLOv7 窄化學生及全寬結構範本，8、16、32 步幅，每層三個錨框、各六個輸出 |

前九列共 27 份主組權重。架構名稱不表示所有同名匯出檔都能使用。必須匹配已識別的 IR、opset、節點順序與連線、輸入輸出、張量名稱及尺寸、錨框、DFL 期望濾波器與其他解碼常數。合法的可變 FP32 張量可以換成同布局的新訓練權重。變更量化方式、輸出順序、改寫圖或不同匯出工具產生的等價結構，可能被保守拒絕。`clean` 在本工具的獨立測試使用替換全部 285 個可學張量的合成模型，沒有使用另行保留的訓練成果。

只接受單檔、內嵌權重的本機一般 ONNX 檔案，大小上限 256 MiB，證書上限 8 MiB。拒絕符號連結、外部張量、稀疏或巢狀模型、自訂運算域、訓練圖和非有限可學數值。若要切換到另一個架構，請使用其對應原檔，不可手動改寫證書的架構欄位。

## 保證的邊界

所有計算均在部署前進行。獲准的位移寫入既有輸出層，節點、維度與模型輸出定義保持不變。這項檢查不估計裝置的實際延遲。

工具重建高分合成參考響應，以原框邊長正規化，檢查單軸兩條邊的平均平方誤差。在規定的參考集合、中心誤差容許值 0.001、半尺寸誤差容許值 0.01 及錨框相對權重 0.5 至 2 內，保守下降下界必須大於 0.000001。若證據不足就保留該軸。這是浮點區間與角點驗證。它不保證真實人臉分布符合假設，也不保證每個錨框、NMS、召回率或 AP 改善。實際用途仍需獨立驗收。

## 離線環境

可執行檔只含 Python 原始碼、解碼常數與結構摘要。沒有第三方模型、資料集、訓練後校正係數表、影像推論引擎或下載程式。驗證環境為 CPython 3.12.15。若電腦已有相符的 Python 環境，只需 `face-cert.pyz`。若要建立新環境，先在本機備妥與平台和 Python 版本相容的五個套件安裝檔，在解壓後目錄執行以下命令。安裝檔不隨工具包散布。

```sh
python3.12 -m venv .face-cert
.face-cert/bin/python -m pip install --no-index --find-links ./wheels -r requirements.txt
.face-cert/bin/python -I face-cert.pyz list
```

安裝後將上文的 `python` 換成 `.face-cert/bin/python`。Windows 請改用 `.face-cert\Scripts\python.exe`。工具的壓縮檔摘要與各 Python 模組摘要列在 [bundle.json](bundle.json)。版本是否可信，仍須以另行取得的可信來源核對。
