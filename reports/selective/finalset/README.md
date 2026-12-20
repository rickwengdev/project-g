# 第三輪外部人臉定位資料封存

這次新增 AFW、PASCAL Faces 和 Medical Mask 三個資料來源。Open Images V5 validation 只補入從未納入專案評測的影像。這四組全數使用原始影像與人臉矩形，未以模型偵測結果選圖、補框或修改難度。本頁只報準備與稽核，不含任何模型分數。資料集最初為第三輪隔離評估準備，仍需另行凍結每批實驗。

|來源|初測影像|初測有效臉|複驗影像|複驗有效臉|原始忽略框（初測、複驗）|
|---|---:|---:|---:|---:|---:|
|AFW|143|332|61|140|37、34|
|PASCAL Faces|593|1,095|254|477|34、21|
|Medical Mask|2,950|4,897|1,266|2,133|0、0|
|Open Images V5 validation|141|144|59|44|0、0|
|合計|3,827|6,468|1,640|2,794|71、55|

OI 初測 67 正、74 負，複驗 28 正、31 負。複驗 PASCAL 有一張只含忽略框，保留忽略語意，空圖誤報不納入該張。評分宜逐域列結果，呈現等權平均時一併列三個新來源的子平均，避免 Medical Mask 大量單人圖主導整體。這些是自訂切分，不等同 WIDER Easy、Medium、Hard 或其他官方測試集。

## 來源與權利

- [Zhu 與 Ramanan 的 AFW 原始研究](https://www.cs.cmu.edu/~deva/papers/face/face-cvpr12.pdf)在 205 張含大臉照片中報告 468 張臉。為統一兩套資料的框定義，本輪固定[人臉框標註修訂的 ECCV 2014 論文](https://projet.liris.cnrs.fr/imagine/pub/proceedings/ECCV-2014/papers/8692/86920720.pdf)所述的修訂方案。使用 [FaceBoxes 公開的 AFW 和 PASCAL 照片連結](https://github.com/sfzhang15/FaceBoxes#testing)與 [face-eval 的兩份修訂 MAT](https://github.com/zzmcdc/face-eval/tree/d5f4d0b1bef7ee55c84cc177a3172105ab63a243/annotations)。205 與 851 張圖逐一核對檔名和寬高。AFW 共 545 框含 71 忽略，PASCAL 共 1,635 框含 55 忽略。依[評估程式](https://github.com/zzmcdc/face-eval/blob/d5f4d0b1bef7ee55c84cc177a3172105ab63a243/database.py)採第六欄旗標。MATLAB 的 xyxy 兩端各減 1，存為零起點左上角與端點差，配合專案含端點的 IoU。原連結未明確提供整包照片與修訂標註可自由再散布的授權。[VOC 照片另受原始 Flickr 權利約束](https://www.robots.ox.ac.uk/~vgg/projects/pascal/VOC/databases.html)。僅保留本機研究評估用途。
- [Humans in the Loop 的 Medical Mask](https://humansintheloop.org/resources/datasets/medical-mask-dataset/)與 [Wobot v4 公開分發](https://www.kaggle.com/datasets/wobotintelligence/face-mask-detection-dataset/versions/4)皆標 CC0。[資料集比較論文](https://www.mdpi.com/2076-3417/11/5/2070)把兩者合稱 MMD。分段讀取中央目錄與有標註的成員。6,024 張只配對到 4,326 份 JSON，未配對的 1,698 張全部排除。15,412 筆註記逐筆與 CSV 多重集合比對。CSV 的四欄名稱容易誤導，數值依原 JSON 順序為左、上、右、下，零起點，寬高取差。真正的臉部類別只有 face_no_mask、face_with_mask、face_with_mask_incorrect、face_other_covering。face_shield 為配件。
- [Open Images V5 資料說明](https://storage.googleapis.com/openimages/web/factsfigures_v5.html)與[下載表](https://storage.googleapis.com/openimages/web/download_v5.html)明載標註採 CC BY 4.0，照片列作 CC BY 2.0，仍需核對個別照片權利。只取 Human face 人工確認正負標籤，排除群組框、畫中人、物件內部、標註衝突與 EXIF 轉向。原座標乘以實際寬高。歷史 5,040 個 validation ID 全排除，201 個候選再排除 1 張視覺相近影像。
- [DARK FACE 的公開鏡像](https://huggingface.co/datasets/hieupth/dark_face/tree/e5da0d1b33edb06d1e5acc2858a6eca56d0daa21)只在本機檢查剩餘圖，最終全部排除。未使用來源不明的權重或可執行序列化物件。影像、逐圖標註與完整索引均留在本機，請勿上傳。公開下載不等於獲得肖像、商業使用或再散布許可。

## 歷史重複與場景

1. 以封存的 73,310 份歷史指紋為基礎，含 WIDER 訓練、驗證、測試、先前各輪外部資料、AgeDB 與 LFW。再加入前兩批 4,064 張，並把 Make ML 全庫 853 張中剩餘的 176 個相異檔案納入。完整對照共 77,550 個檔案。歷史標註和測試結果不參與選樣。
2. 比較原始 SHA-256 與 BGR 解碼 SHA-256，另查 32×32 灰階縮圖、水平鏡像與雙向中心裁切。候選內先合併高度相似圖，再以較寬鬆門檻連成場景組。觸及舊圖的連通分量整組排除。實際門檻、各階段數量與資料雜湊保存在 [audit.json](audit.json)。
3. 對四組候選與 Make ML 的 848 個相異檔案再作局部 ORB 比對。以稀疏的 24 位元片段共現選候選對，以部分仿射幾何一致性確認。205 對候選中有 13 對涉及舊圖，49 對新圖高度關聯，另 13 對新圖弱關聯。舊圖關聯排除，強關聯僅留一張，弱關聯保持同批。這是未使用人臉模型的近重複檢查，局部比對未涵蓋所有歷史庫。
4. DARK FACE 的 6,000 張先排除 768 張舊圖和距舊圖拍攝時間不超過 10 秒的 2,460 張，另排除 2 張框異常。2,770 張候選中，2,754 張近似舊場景，8 張與舊場景間接相連，只有 8 張倖存。整域排除，門檻未放寬。只計算拍攝時差，沒有發布拍攝日期或位置。
5. 依種子 24122289 把同場景綁定後分配，從單張群組補足各層約 70% 的初測額度。AFW 與 PASCAL 按有效臉數是否大於一分層，MMD 再分全遮蓋、混合、全無遮蓋，OI 按正負標籤分層。初測共 3,819 個場景組，複驗 1,635 組。MMD 分別有 8 與 5 個雙張組，各組內重抽時同增同減。其他域只有單張組。兩批無共同場景組。
6. 實體落盤後重新逐張解碼並核查 5,467 份雜湊、寬高與縮圖。圖號、檔案、解碼像素和檢出的場景組均無跨批交集，保證範圍止於這些可檢查項。可能仍有大幅裁切、相同人物的不同照片、相近背景及未知的預訓練重疊。

## Medical Mask 漏標敏感度

原始標註沒有獨立 Person 欄位，不能用人數驗證人臉是否全部標出。初篩整張排除無人臉框 12 張、幾何無效 1 張、人臉框互相 IoU 至少 0.80 的 21 張、口罩或眼鏡等配件找不到任何合理人臉對應 14 張。另排除與舊圖相近的 14 張及同批近重複 48 張，最後 4,216 張保留原有有效人臉。

嚴格敏感度子集會排除含下列註記的整張圖。人臉碰邊、最小邊短於 16 像素、與另一臉的 IoU 至少 0.5、口罩配件數與戴口罩類別不相容、配件找不到對應或可同時對應多張臉。配件須至少覆蓋較小矩形的 50%，非口罩配件允許延展人臉框。逐臉一致性註記與原有 valid 分開。此規則不新增框，不把可疑臉改成負例。

|批次|主分析圖／臉|嚴格敏感度圖／臉|碰邊圖|口罩數不符圖|多重配件對應圖|
|---|---:|---:|---:|---:|---:|
|初測|2,950／4,897|2,624／3,978|223|46|105|
|複驗|1,266／2,133|1,126／1,705|96|23|41|

一張圖可能同時符合多種警示。子集會改變遮擋與難度分布，僅用來驗證結論是否依賴這些樣本。若漏標的是完全沒有註記或配件的旁人，這個方法仍然看不出來。

## 鎖定與重現

[初測鎖](lock.json)、[複驗鎖](confirm_lock.json)均綁定同一份稽核摘要。讀取器內固定兩個 SHA-256，只有另立對應批次的實驗凍結檔才能透過公開 API 讀取。初測讀取器不載入複驗清單。這是防止誤用的程序控制，檔案系統仍由研究人員持有。實驗數字出現後不可回頭改抽樣規則或補換資料。程式與合成驗證入口見 [finalset](../../../experiments/selective/finalset/README.md)。
