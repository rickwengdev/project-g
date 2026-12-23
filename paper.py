"""Build the course paper from saved experiment records. Run with docx and reportlab."""
import json
from pathlib import Path
from docx import Document
from docx.shared import Pt, Inches, RGBColor
from docx.oxml.ns import qn
from docx.oxml import OxmlElement
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.pdfgen.canvas import Canvas
from reportlab.lib.utils import simpleSplit
from reportlab.lib.colors import HexColor
from reportlab.lib.styles import ParagraphStyle
from reportlab.platypus import Paragraph

base=Path(__file__).resolve().parent
reports=base/'reports/course'
out=base/'final'
out.mkdir(exist_ok=True)
long=reports/'cnn_v2/long'
read=lambda p:json.loads(p.read_text(encoding='utf8'))
pct=lambda x:f'{x:.2%}'
doc=Document()
sec=doc.sections[0]
sec.page_width,sec.page_height=Inches(8.5),Inches(11)
sec.left_margin=sec.right_margin=sec.top_margin=sec.bottom_margin=Inches(1)
for name,size in [('Normal',12),('Heading 1',17),('Heading 2',14),('Title',18)]:
    st=doc.styles[name]
    st.font.name='Times New Roman'
    st.element.rPr.rFonts.set(qn('w:eastAsia'),'Microsoft JhengHei')
    st.font.size=Pt(size)
    st.font.bold=name!='Normal'
    st.font.color.rgb=RGBColor.from_string('000000')
    st.paragraph_format.space_after=Pt(6)
    st.paragraph_format.space_before=Pt(0 if name!='Heading 2' else 9)
    st.paragraph_format.line_spacing=Pt(16 if name=='Normal' else size+5)
    for border in st.element.xpath('./w:pPr/w:pBdr/w:bottom'):
        border.set(qn('w:val'),'nil')
footer=sec.footer.paragraphs[0]
footer.alignment=1
fld=OxmlElement('w:fldSimple')
fld.set(qn('w:instr'),'PAGE')
footer._p.append(fld)
for name,path in [('J','msjh.ttc'),('B','msjhbd.ttc')]:
    pdfmetrics.registerFont(TTFont(name,'C:/Windows/Fonts/'+path))
pdf=Canvas(str(out/'Project-G.pdf'),pagesize=(612,792))
pdf.setTitle('Project G 多尺度人臉偵測與近照漏檢改善')
navy='#15364B'
green='#006D62'
page=0
y=0


def start(title):
    global page,y
    if page:
        print('bottom',page,round(y))
        pdf.showPage()
    page+=1
    if page==1:
        doc.add_paragraph("Project G　Deep Learning 期末專題")
    p=doc.add_paragraph(title,'Title' if page==1 else 'Heading 1')
    if page>1:p.paragraph_format.page_break_before=True
    pdf.setFont('B',10)
    pdf.setFillColor(HexColor(green))
    pdf.drawString(58,748,'PROJECT G     DEEP LEARNING 期末專題')
    pdf.drawRightString(554,748,f'{page:02d}')
    pdf.setStrokeColor(HexColor('#92B8B6'))
    pdf.line(58,736,554,736)
    pdf.setFont('B',19)
    pdf.setFillColor(HexColor(navy))
    pdf.drawString(58,699,title)
    y=679


def h(v):
    global y
    doc.add_heading(v,2)
    pdf.setFont('B',14)
    pdf.setFillColor(HexColor(green))
    pdf.drawString(58,y-18,v)
    y-=27


def para(v,small=False):
    global y
    p=doc.add_paragraph(v)
    if small:
        p.runs[0].font.size=Pt(10)
    size=10 if small else 11.5
    a=Paragraph(v,ParagraphStyle('normal',fontName='J',fontSize=size,leading=size*1.58,
                                wordWrap='CJK',textColor=HexColor(navy)))
    _,height=a.wrap(496,800)
    y-=height
    a.drawOn(pdf,58,y)
    y-=7


def table(rows,widths):
    global y
    assert sum(widths)==496
    t=doc.add_table(rows=len(rows),cols=len(widths))
    t.autofit=False
    for j,w in enumerate(widths):
        t.columns[j].width=Pt(w*468/496)
    for i,row in enumerate(rows):
        if i==0:
            t.rows[i]._tr.get_or_add_trPr().append(OxmlElement('w:tblHeader'))
        bg='15364B' if not i else ('E5F2F1' if i%2 else 'F3F6F8')
        pdf.setFillColor(HexColor('#'+bg))
        pdf.rect(58,y-27,496,27,stroke=0,fill=1)
        x=58
        for j,v in enumerate(row):
            c=t.cell(i,j)
            c.width=Pt(widths[j]*468/496)
            sh=OxmlElement('w:shd')
            sh.set(qn('w:fill'),bg)
            c._tc.get_or_add_tcPr().append(sh)
            p=c.paragraphs[0]
            p.alignment=2 if j else 0
            p.paragraph_format.space_before=Pt(3)
            p.paragraph_format.space_after=Pt(3)
            r=p.add_run(str(v))
            r.bold=not i
            r.font.size=Pt(10)
            r.font.color.rgb=RGBColor.from_string('FFFFFF' if not i else '15364B')
            pdf.setFillColor(HexColor('#FFFFFF' if not i else navy))
            font='J' if i else 'B'
            size=min(10.5,(widths[j]-10)*10/pdfmetrics.stringWidth(str(v),font,10))
            assert size>8,(v,size)
            pdf.setFont(font,size)
            if j:pdf.drawRightString(x+widths[j]-6,y-18,str(v))
            else:pdf.drawString(x+6,y-18,str(v))
            x+=widths[j]
        y-=27
    y-=10


r=read(long/'eval.json')
history=read(long/'training.json')
cal=read(long/'calibration.json')
old=read(reports/'cnn_v2/full_eval.json')
a=old['fddb_pooled']
b=r['fddb_tuned']
w=r['wider_tuned']
q=r['score']
c=r['close']
cp=c['new_portrait']
cs=c['new_standard']
first=read(reports/'cnn/eval.json')
extra=read(long/'portrait.json')
assert extra['sha256']==r['sha256'] and extra['old_sha256']==old['sha256']
rev=reports/'cnn_v2/consensus'
fd=read(rev/'fddb.json')
remain=read(rev/'fddb_remaining.json')
wi=read(rev/'wider.json')
co=read(rev/'independent.json')
speed=read(rev/'latency.json')
policy=read(rev/'policy.json')
assert policy['config']['checkpoint112']==r['sha256']
start('多尺度人臉偵測與跨域驗證')
h('摘要')
para('本專題研究多尺度人臉偵測如何在減少誤報的同時保留召回率。以 RTX 4080 將卷積網路訓練至第 112 輪後，FDDB 的召回率雖然上升，平均精度卻下降。我們加入六視角融合，整合兩個訓練階段、水平翻轉與縮小影像的預測，降低缺乏其他視角支持的候選框分數。')
para(f'在 FDDB 回測中，融合使 AP50 從 {pct(b["ap50"])} 提高至 {pct(fd["ap50"])}，誤報從 805 個降至 {fd["fp"]} 個，召回率達 {pct(fd["recall"])}。固定設定後，在獨立 COCO-WholeBody 樣本上，AP50 從 {pct(co["baseline"]["ap50"])} 提高至 {pct(co["consensus"]["ap50"])}。')
para('近照結果受取景方式影響。多尺度模式改善了人工置中裁切的命中率，但在 51 張未裁切的大臉照片中，比舊版少命中 5 張。系統因此保留兩種近照模式。')
para('關鍵詞　人臉偵測、卷積神經網路、特徵金字塔、召回率、跨資料集驗證',True)
h('一、研究問題與系統範圍')
para('當偵測器漏掉人臉，系統就無法執行後續比對或估齡。因此，我們將召回率列為主要操作指標，同時追蹤誤報，避免單靠降低分數門檻得到過多無效框。')
table([['實驗問題','對照設計'],['延長訓練能否減少漏檢？','固定 0.50 門檻，比較第 16 與 112 輪'],['調整門檻的代價為何？','同一權重比較漏檢數與誤報數'],['近照留白是否有效？','同一批裁切影像配對比較命中率'],['融合能否跨域改善？','凍結權重及門檻後測試外部資料']],[201,295])
para('主實驗只測量人臉框。GUI 另以五官定位協助身分辨識與外觀估齡，這兩項輸出的正確率需要各自驗證。')
start('二、實驗資料與模型設計')
h('資料切分與防止重複')
para('訓練資料來自 WIDER FACE [1]。程式排除重複像素、與公開驗證集近似的影像及既有校準樣本，以雜湊核對標註清單。另留 192 張影像調整分數門檻，不參與權重更新。')
table([['資料分組','影像數','標註臉數','用途'],['WIDER 訓練','12,362','151,279','更新網路參數'],['WIDER 保留','192','2,508','選擇門檻'],['WIDER Hard','3,226','31,958','評估困難樣本'],['FDDB','2,838','5,156','跨資料集驗證']],[150,84,94,168])
para('FDDB [2] 原有 2,845 張影像。經像素與感知雜湊篩查後排除 7 張。程式將橢圓標註轉為軸對齊外接矩形。此處報告專題的矩形框分數。影像去重無法保證不同資料集的人物身分互斥。')
h('從隨機權重建立多尺度卷積網路')
para('模型將原始照片等比例縮放，補灰邊至 640 × 640。骨幹輸出步長為 8、16、32 的特徵圖，FPN [3] 將各層投影至 48 通道，再由深至淺上採樣相加。每個網格預測人臉分數、中心偏移與對數寬高，總計 8,400 個預測位置，模型共有 499,615 個可訓練參數。')
para('標註依長邊 40 與 96 像素分級。若短邊不足 5 像素便排除，同格僅保留面積最大的框。這項規則保留 124,279 個正目標，也限制模型學習極小或密集人臉的能力。')
h('損失與資料增強')
para('分類採焦點損失 [4]，降低容易分類的背景對梯度的影響。邊界框採 CIoU [5]，考慮重疊、中心距離與長寬比。迴歸項權重為 1.5。除水平翻轉及亮度、對比擾動外，Mosaic [6] 將四張影像拼入同一畫布並重算標註。')
start('三、消融實驗與續訓方法')
h('控制訓練預算的消融實驗')
para('四組由相同種子初始化，各訓練 16 輪。每次移除一個模組，保留其餘訓練設定。移除 FPN 的版本仍保有三個預測頭，只停止跨層相加。AP50、AP75 分別使用 0.50、0.75 的交並比要求。')
rows=[['第 16 輪配置','Hard AP50','Hard AP75','FDDB AP50','FDDB AP75']]
for arm,name in [('full','完整模型'),('no_fpn','移除 FPN'),('no_ciou','改用 Smooth L1'),('no_mosaic','移除 Mosaic')]:
    z=read(reports/f'cnn_v2/{arm}_eval.json')
    rows.append([name,pct(z['wider_ap50']['hard']),pct(z['wider_ap75']['hard']),pct(z['fddb_pooled']['ap50']),pct(z['fddb_pooled']['ap75'])])
table(rows,[130,90,90,93,93])
para('加入 FPN 後，WIDER Hard AP50 提高 4.29 個百分點，FDDB AP75 卻下降 2.34 個百分點。Mosaic 使 Hard AP50 提高 2.44 個百分點，對 FDDB AP50 的影響僅為負 0.07 個百分點。實驗採單一種子，無法排除小幅差距來自訓練波動。')
h('第 17 至 112 輪')
para('第 16 輪只保存指數移動平均權重（EMA）。我們載入完整模型的 EMA，重新建立 AdamW 與 OneCycle 排程，以 0.0015 為峰值學習率。每批 96 張影像，在 RTX 4080 上以 BF16 混合精度續訓。第 17 至 96 輪約四分之一輸入採 Mosaic，最後 16 輪關閉拼接。')
para(f'續訓共執行 12,384 次梯度更新，累計訓練時間為 {sum(i["seconds"] for i in history[16:])/60:.1f} 分鐘。平均訓練損失由第 16 輪的 {history[15]["loss"]:.3f} 降至第 112 輪的 {history[-1]["loss"]:.3f}。本研究固定評估最後一輪 EMA，未依外部成績挑選輪次。')
h('門檻選擇')
para(f'精確率 P 為正確框占所有預測框的比例，召回率 R 為找出的標註臉占全部標註臉的比例。以 0.01 為間距掃描 0.15 至 0.80。在保留集 P 至少為 75% 的候選中，選擇 F2 = 5PR / (4P + R) 最高的門檻 {q:.2f}。')
start('四、單一模型的跨資料集基準')
h('固定門檻與調整門檻的效果')
para('各資料集均使用相同權重。候選分數下限為 0.05，非極大值抑制門檻為 0.40。下表採用矩形框交並比至少 0.50、一個標註最多命中一次的統一計分。每個資料集的前兩列固定門檻，後兩列固定模型。')
rows=[['資料集與輪數','門檻','精確率','召回率','漏檢數','誤報數']]
for name,prior,key in [('Hard',old['wider_hard_pooled'],'wider'),('FDDB',a,'fddb')]:
    for epoch,threshold,d in [(16,.5,prior),(112,.5,r[key+'_fixed']),(112,q,r[key+'_tuned'])]:
        rows.append([f'{name} 第 {epoch} 輪',f'{threshold:.2f}',pct(d['precision']),pct(d['recall']),f'{d["faces"]-d["tp"]:,}',f'{d["fp"]:,}'])
table(rows,[135,60,80,80,71,70])
para(f'相較第 16 輪的 0.50 設定，新設定在 Hard 多找到 {w["tp"]-9590:,} 張臉，誤報增加 {w["fp"]-2158:,} 個。FDDB 多找到 {b["tp"]-3312:,} 張臉，誤報增加 {b["fp"]-149:,} 個。保留集的精確率條件並不保證其他資料集達到同一水準。')
h('跨分數門檻的平均精度')
table([['分組','16 輪 AP50','112 輪 AP50','16 輪 AP75','112 輪 AP75']]+[[name,pct(old['wider_ap50'][k]),pct(r['wider_ap50'][k]),pct(old['wider_ap75'][k]),pct(r['wider_ap75'][k])] for k,name in [('easy','Easy'),('medium','Medium'),('hard','Hard')]]+[['FDDB',pct(a['ap50']),pct(b['ap50']),pct(a['ap75']),pct(b['ap75'])]],[92,101,101,101,101])
para('WIDER 三組 AP 使用公開難度遮罩、含端點像素座標和 1,000 個分數門檻。FDDB 的 AP 由矩形框精確率包絡積分計算。不同資料集的臉部尺寸、標註與計分慣例不同，應在同一列比較兩個版本。',True)
start('五、近照漏檢與實際操作')
h('同一張人臉的配對測試')
para(f'從 FDDB 每張影像取面積最大的標註框，只保留短邊至少 60 像素且完整落在畫面內者。以框中心裁出邊長為長邊 1.65 倍的正方形，越界處補灰。共產生 {cp["n"]:,} 張裁切影像。這是一項已知位置的尺度壓力測試，不能解讀為另一批獨立外部資料。')
rows=[['輪數與模式','門檻','命中率','漏檢數','其他框']]
for k,name,th in [('old_standard','16 輪原圖',.5),('old_portrait','16 輪留白',.4),('new_fixed','112 輪原圖',.5),('new_standard','112 輪原圖',q),('new_portrait','112 輪留白',q)]:
    d=c[k]
    rows.append([name,f'{th:.2f}',pct(d['recall']),str(d['misses']),str(d['other_boxes'])])
table(rows,[150,75,95,88,88])
paired=c['new_standard_vs_new_portrait']
para(f'固定第 112 輪與門檻 {q:.2f}，將影像長邊由 640 縮到約 213 像素，再置中補灰。留白後原本漏掉的 {paired["gained"]:,} 張改為命中，原本命中的 {paired["lost"]:,} 張改為漏檢。其他框可能包含旁人或重複框，不能全算成誤報。')
h('追加分析：單人多尺度近照')
para(f'觀察到單尺度退步後，我們另測長邊 160、256、384 像素，採 0.40 門檻。篩選居中且尺寸合理的最高分框，無候選時才用第 16 輪補位。相同裁切樣本中命中 {extra["hits"]:,} 張（{pct(extra["recall"])}），漏掉 {extra["misses"]} 張。系統共啟用備援 {extra["fallback"]} 次。相較舊近照模式，新增 {extra["gained"]} 次命中，也失去 {extra["lost"]} 次。這是探索性結果，限於單人居中情境。')
h('本機介面與下游任務')
para('從 Demo.cmd 切換近照、原圖與原版 INT8，可在同一張照片上比較。自訓模型產生所有偵測框。SCRFD 提供五點定位，兩者以交並比至少 0.35 一對一配對。缺少可靠五官或臉太小時，只顯示偵測框，不推測身分和年齡。')
para('既有 AgeDB 實驗採身分分離切分。在 3,269 張成功偵測的測試照上，殘差 MLP 估齡平均絕對誤差為 6.97 歲，Ridge 為 7.29 歲。這些結果來自原版 INT8 管線。本次只重新評估人臉偵測，不將原版數字套用到新管線。')
start('六、六視角融合與誤報分析')
h('為何保留第 16 輪的權重')
para('第 16 輪模型在 FDDB 的 AP50 較高，第 112 輪模型則在固定門檻下找到較多臉。兩個模型各處理原圖及其水平翻轉圖，第 112 輪再處理縮小一半後置中補灰的兩個方向。六次推論共用既有模型，無須重新訓練。')
para('各視角先以 0.10 過濾候選，每次最多保留 350 框。還原座標後按交並比配對。融合分數由 65% 加權平均及 35% 最大值組成，缺少支持的視角以零分計入。小臉降低縮小視角的權重，最後以 0.40 的非極大值抑制去除重複框。')
h('門檻選擇與回測')
para('以固定雜湊排序取出 852 張 FDDB 影像。在這組及 WIDER 保留集分別尋找可維持 72.2% 與 33.2% 召回率的最高門檻，取兩者較低的 0.491。下表比較完整部署設定，包含候選生成與門檻的改變。FDDB 曾參與開發，因此屬於回測。')
def score_row(name,d):
    return [name,pct(d['ap50']),pct(d['precision']),pct(d['recall']),str(d['fp'])]
table([['資料與方法','AP50','精確率','召回率','誤報數'],score_row('FDDB 單模型',r['fddb_fixed']),score_row('FDDB 融合',fd),score_row('Hard 單模型',r['wider_fixed']),score_row('Hard 融合',wi)],[160,84,84,84,84])
para(f'表內使用統一矩形框積分。FDDB 多找到 {fd["tp"]-3713} 張臉，誤報減少 {(805-fd["fp"])/805:.2%}。另外檢查未用於選門檻的 1,986 張 FDDB 影像，AP50 從 {pct(remain["single"]["ap50"])} 提升至 {pct(remain["fused"]["ap50"])}，誤報由 565 個降至 300 個。')
h('推論成本')
para(f'在 RTX 4080 上預熱 5 次，再計時 100 張 WIDER 影像。單張偵測中位耗時由 {speed["single"]["p50_ms"]:.2f} 毫秒增加至 {speed["combined"]["p50_ms"]:.2f} 毫秒。計時涵蓋已縮放影像的推論與解碼，不含讀檔、辨識、估齡或 GUI 顯示。')
start('七、獨立資料集與近照驗證')
h('COCO-WholeBody 的資料範圍')
para('凍結融合規則後，使用 COCO-WholeBody 驗證集 [7]。從至少有一個有效臉框的 1,169 張照片中，以像素與感知雜湊比對 WIDER、FDDB、AgeDB 及同批照片，剔除 1 張近似影像，留下 1,168 張照片和 2,012 個有效臉框。篩查只針對影像重複，無法保證每個人物身分都不同。')
table([['偵測方法','AP50','AP75','召回率','未配對框']]+[[name,pct(d['ap50']),pct(d['ap75']),pct(d['recall']),f'{d["fp"]:,}'] for name,d in [('112 輪單模型',co['baseline']),('六視角融合',co['consensus'])]],[136,83,83,90,104])
para('融合多命中 226 張臉，未配對框少了 320 個。COCO 的臉框依臉部關鍵點外接矩形定義，有效標註未涵蓋所有可見人臉。未配對框不一定是真正誤報。AP75 仍低於 1%，顯示嚴格定位未能跨標註規則穩定泛化。')
h('裁切照與未裁切大臉分開評估')
para('裁切組沿用第五節的取景規則。未裁切組要求只有一個有效臉框、完整落在影像內、短邊至少 60 像素且達影像短邊的四分之一。兩組可能來自同一張照片，不能相加。兩種近照模式都用 0.40 門檻，目標框交並比至少 0.50 才算命中。')
def hit_row(name,d):
    n=d['n']
    return [name,str(n),f'{d["old"]}（{d["old"]/n:.2%}）',f'{d["new"]}（{d["new"]/n:.2%}）']
table([['取景方式','張數','16 輪單尺度','多尺度含備援'],hit_row('置中裁切',co['cropped']),hit_row('未裁切大臉',co['native'])],[120,70,153,153])
para('置中裁切組有 22 張由漏檢轉為命中，4 張反向變化。未裁切組只找回 2 張，卻漏掉原先找到的 7 張。單人多尺度模式偏好居中的候選，應再檢查偏離中心的臉。兩種取景的結果無法直接推廣到所有自拍或合照。')
start('八、結論、限制與參考文獻')
h('結論與操作建議')
para('在這次比較中，六視角融合提升了 FDDB、WIDER Hard 與 COCO 樣本的 AP50 和召回率，同時減少未配對框。代價是推論時間增加。一般照片可用「六視角融合」，需要更低延遲時可切回「固定 0.50」。')
para('置中的大頭照可先用「CNN 2 近照」，未裁切的近照可比較「16 輪近照」。因未裁切組只有 51 張，還需要更多不同背景、角度與構圖的獨立照片。本次沒有測試全無人臉的影像，不能據此推估空景誤報率。')
h('重現方式與使用限制')
para('在原專案及已備妥的資料快取上，執行 Train112.cmd 準備兩套權重，再執行 Consensus.cmd。融合設定與評估紀錄位於 reports/course/cnn_v2/consensus。')
para('本系統僅供課程研究。展示限於獲得同意的照片，暫存名單隨視窗關閉清除。估齡結果不適合用於驗證法定年齡，身分比對結果也不宜單獨作為存取控制依據。')
h('參考文獻')
for item in [
'[1] Yang, S. et al. (2016). WIDER FACE: A Face Detection Benchmark. CVPR. arXiv:1511.06523.',
'[2] Jain, V. & Learned-Miller, E. (2010). FDDB: A Benchmark for Face Detection in Unconstrained Settings. University of Massachusetts Amherst, UM-CS-2010-009.',
'[3] Lin, T.-Y. et al. (2017). Feature Pyramid Networks for Object Detection. CVPR. arXiv:1612.03144.',
'[4] Lin, T.-Y. et al. (2017). Focal Loss for Dense Object Detection. ICCV. arXiv:1708.02002.',
'[5] Zheng, Z. et al. (2020). Distance-IoU Loss: Faster and Better Learning for Bounding Box Regression. AAAI. arXiv:1911.08287.',
'[6] Bochkovskiy, A. et al. (2020). YOLOv4: Optimal Speed and Accuracy of Object Detection. arXiv:2004.10934.',
'[7] Jin, S. et al. (2020). Whole-Body Human Pose Estimation in the Wild. ECCV. arXiv:2007.11858.']:
    para(item,True)
print('bottom',page,round(y))
pdf.save()
doc.save(out/'Project-G.docx')
import pypdfium2 as pdfium
dest=base/'data/print'
dest.mkdir(exist_ok=True)
for i,pg in enumerate(pdfium.PdfDocument(out/'Project-G.pdf')):
    pg.render(scale=1.2).to_pil().save(dest/f'p{i+1}.png')
