# 候選資料調查補充

[本次正式採用的四個資料來源](README.md)已有實際取得與雜湊稽核。以下來源未進入本次實驗。

|候選|可用性與限制|
|---|---|
|[MAFA](https://openaccess.thecvf.com/content_cvpr_2017/papers/Ge_Detecting_Masked_Faces_CVPR_2017_paper.pdf)|30,811 張，35,806 張遮擋臉。[後續標註工作](https://github.com/ElenaRyumina/AnnotationMAFA)指出主要關注遮擋，不宜把無口罩的旁人直接算成偽陽性。公開鏡像授權仍需確認。|
|[MALF](https://www.cs.utoronto.ca/~byang/papers/malf_fg15.pdf)|5,250 張、11,931 臉，以兩人畫框、一人覆核。論文只取出 250 張作提供標註的範例，另 5,000 張是測試樣本。尚未驗證全部原標註的合法釋出。|
|[CMU＋MIT](https://faculty.ucmerced.edu/mhyang/face-detection-survey.html)|130 張、507 張正面臉。[原標註描述](https://sites.ecse.rpi.edu/~cvrl/database/other_Eye_Database.htm)以五官位置為主，從地標轉換會把人工選擇的外框幾何帶入測試。|
|[COCO-WholeBody](https://github.com/jin-s13/COCO-WholeBody)|[官方格式](https://github.com/jin-s13/COCO-WholeBody/blob/master/data_format.md)含 face_box 和 face_valid。[論文](https://www.ecva.net/papers/eccv_2020/papers_ECCV/papers/123540188.pdf)把最終框定義為關鍵點最小外接矩形，且遮擋、無法標記的臉會缺失。僅限非商業研究，適合定位敏感度，不宜直接作所有人臉的偵測 AP。|
|[dlib 訓練資料](https://github.com/davisking/dlib-models)|作者手工標框，但來源混入 WIDER、PASCAL 與其他資料，需先確認逐圖來源和授權。|
|[Faces for COCO](https://github.com/ACI-Institute/faces4coco)|以 WIDER 訓練的 YOLO 類模型自動產生框，不適合用來驗證新算子能否超越原有模型。|
