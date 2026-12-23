"""Local classroom demo. Gallery and photos live in memory only."""
import json
import hashlib
from functools import partial
import tkinter as tk
from tkinter import filedialog, messagebox
from tempfile import TemporaryDirectory
from pathlib import Path
from PIL import Image, ImageTk
from app import Pipeline, demo_frames, draw, read_image, cv2, np

MODES = ("CNN 2 近照", "CNN 2 原圖", "原版 INT8")


def preview(pipe, frame):
    results = pipe.analyze(frame)
    image = Image.fromarray(cv2.cvtColor(draw(frame, results), cv2.COLOR_BGR2RGB))
    scale = min(820/image.width, 410/image.height)
    image = image.resize((max(1,int(image.width*scale)), max(1,int(image.height*scale))),
                         Image.Resampling.LANCZOS)
    return image, results


def detectors(base):
    path = Path(__file__).resolve().parent / "data/course_cnn/v2/full.pt"
    project = Path(__file__).resolve().parent
    weights = path.with_name('long.pt')
    report = project/'reports/course/cnn_v2/long/eval.json'
    if weights.exists() and report.exists():
        result = json.loads(report.read_text())
        if hashlib.sha256(weights.read_bytes()).hexdigest()!=result['sha256']:
            raise ValueError("Weights changed. Run cnn112_eval.py before starting this demo.")
        from cnn112_eval import LongModel
        from cnn2_infer import Hybrid, Predictor, Portrait
        cnn = LongModel()
        def option(portrait,score):
            det = Hybrid(partial(cnn.detect,portrait=portrait,score=score),base)
            det.score = score
            return det
        from stable_portrait import StablePortrait
        from fast_consensus import FastConsensus
        portrait = json.loads(report.with_name('portrait.json').read_text())
        if portrait['sha256']!=result['sha256'] or portrait['old_sha256']!=hashlib.sha256(path.read_bytes()).hexdigest():
            raise ValueError("Portrait checkpoints changed. Run cnn112_portrait.py first.")
        early = Predictor()
        detector = FastConsensus(cnn,early)
        close = Hybrid(StablePortrait(cnn,early),base)
        close.score = .40
        legacy = Hybrid(Portrait(early),base)
        legacy.score = .4
        options = {MODES[0]:close}
        policy = report.parent.parent/'consensus'/'policy.json'
        if policy.exists():
            from consensus import CONFIG
            saved = json.loads(policy.read_text())
            if saved['config'] != CONFIG:
                raise ValueError("The combined detector and the checkpoints do not match")
            score = saved['threshold']
            combined = Hybrid(partial(detector.detect,threshold=score),base)
            combined.score = score
            options['六視角融合'] = combined
        options.update({'16 輪近照':legacy, MODES[1]:option(False,result['score']),
                        '固定 0.50':option(False,.5),MODES[2]:base})
        return options
    if not path.is_file():
        return {MODES[2]:base}
    from cnn2_infer import Predictor, Portrait, Hybrid
    cnn = Predictor()
    return {MODES[0]:Hybrid(Portrait(cnn),base), MODES[1]:Hybrid(cnn,base), MODES[2]:base}


def run(pipe):
    root = tk.Tk()
    root.title("Project G   /   Deep Learning")
    navy, panel_bg, mint, white = "#102533", "#091b27", "#81ebc6", "#eff8f9"
    root.configure(bg=navy)
    root.option_add("*Font", "{Microsoft JhengHei} 10")
    root.report_callback_exception = lambda cls,error,tb: messagebox.showerror("無法分析照片",str(error))
    top = tk.Frame(root, bg=navy)
    top.pack(fill="x", padx=22, pady=(14,8))
    tk.Label(top, text="Project G    人臉辨識與估齡", font=("Microsoft JhengHei", 16, "bold"),
             bg=navy, fg=white).pack(side="left")
    options = detectors(pipe.det)
    mode = tk.StringVar(value=next(iter(options)))
    current = [None]
    controls = tk.Frame(root,bg=navy)
    controls.pack(pady=(0,5))
    model_info = tk.Label(root, fg=mint, bg=navy)
    model_info.pack(pady=(0,7))
    panel = tk.Label(root, bg=panel_bg, borderwidth=0, padx=0,pady=0)
    panel.pack(fill="x",padx=22)
    status = tk.Label(root, fg=white, bg=navy, wraplength=820, font=("Microsoft JhengHei", 11,"bold"))
    status.pack(pady=9)
    bar = tk.Frame(root, bg=navy)
    bar.pack()
    tk.Label(root, text="僅使用已獲同意的照片。關閉視窗即清除暫存名單。年齡為模型估計值。",
             bg=navy,fg="#a5bac7").pack(pady=10)

    def show(frame):
        pipe.det = options[mode.get()]
        image,rows = preview(pipe,frame)
        current[0] = frame
        panel.photo = ImageTk.PhotoImage(image)
        panel.configure(image=panel.photo,width=840,height=410)
        info = {MODES[0]:"640 × 640　·　近照留白　·　門檻 0.40",
                MODES[1]:"640 × 640　·　正式評估設定　·　門檻 0.50",
                MODES[2]:"SCRFD INT8　·　原版偵測及定位"}
        if hasattr(pipe.det,'score'):
            text = f"112 輪　640 × 640　原圖　門檻 {pipe.det.score:.2f}"
            if mode.get()==MODES[0]:
                text = '單人近照　多尺度定位與鏡像複查　·　門檻 0.40'
            elif mode.get()=='六視角融合':
                text = f"16 與 112 輪批次融合　多人／一般照　門檻 {pipe.det.score:.3f}"
            elif mode.get()=='16 輪近照':
                text = "16 輪　單尺度留白　門檻 0.40"
        else:
            text = info[mode.get()]
        if mode.get()!=MODES[2]:
            text = "自訓 FPN　·　"+text+"　·　SCRFD 補五點定位"
        model_info.configure(text=text)
        labels = {"matched":"已登錄", "unknown":"陌生人", "no_gallery":"未比對"}
        details = []
        for r in rows[:3]:
            if r["estimated_age"] is None:
                details.append("僅偵測到人臉框")
            else:
                lo,hi = r["age_interval"]
                details.append(f'{labels[r["status"]]}　分數 {r["detection"]:.2f}　約 {r["estimated_age"]} 歲（{lo}–{hi} 歲）')
        if len(rows)>3:
            details = [f"共 {len(rows)} 張人臉，顯示前三筆"]+details
        status.configure(text="  /  ".join(details) or "未偵測到人臉。若是大頭照，請試試「CNN 2 近照」。")

    def choose(enroll=False):
        file = filedialog.askopenfilename(filetypes=[("照片", "*.jpg *.jpeg *.png *.webp *.bmp")])
        if file:
            frame = read_image(file)
            if enroll:
                pipe.db = {"Demo": pipe.encode_one(frame)}
            show(frame)

    enrollment,known,unknown = demo_frames()
    sample = pipe.pool(np.stack([pipe.encode_one(im) for im in enrollment]))

    def example(frame):
        pipe.db = {"Demo": sample}
        show(frame)

    for label in options:
        tk.Radiobutton(controls,text=label,value=label,variable=mode,indicatoron=False,
                       command=lambda: show(current[0]),bg="#244154",fg=white,
                       activebackground="#38617b",activeforeground=white,selectcolor="#007259",
                       padx=10,pady=6,relief="flat",borderwidth=0).pack(side="left",padx=1)
    for label,fn in [("範例・已登錄者",lambda: example(known)),("範例・陌生人",lambda: example(unknown)),
                     ("替換登錄照片",lambda: choose(True)),("分析照片",choose)]:
        tk.Button(bar,text=label,padx=15,pady=6,relief="flat",fg=navy,
                  bg=mint if label=="分析照片" else "#deedea",command=fn).pack(side="left",padx=4)
    example(known)
    root.mainloop()


if __name__ == "__main__":
    with TemporaryDirectory() as tmp:
        run(Pipeline(Path(tmp)/"demo.npz", deep_age=True))


