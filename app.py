"""Local only. Camera requires 'live' or explicit 'detect --camera'."""

import argparse
import json
import os
import tempfile
from pathlib import Path

from engine import MODELS, ROOT, Crowd, Detector, Encoder, cv2, np
from model import Heads, centroid
from portrait import PortraitEncoder, PortraitHeads, portrait_detector

PRIVATE = ROOT / "private"
DEFAULT_DB = PRIVATE / "gallery.npz"


def load_db(path, version):
    if not path.exists():
        return {}
    with np.load(path, allow_pickle=False) as f:
        if f["version"].item() != version:
            raise ValueError("這份名單使用不同版本的模型，請改用原版模型或另建名單。")
        return dict(zip(f["names"].tolist(), f["vectors"], strict=True))


def save_db(path, version, db, width=513):
    path.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as temp:
        np.savez(
            temp,
            version=version,
            names=np.array(list(db), dtype=str),
            vectors=np.asarray(list(db.values()), np.float32).reshape(-1, width),
        )
    os.replace(temp.name, path)


def read_image(file):
    raw = np.frombuffer(Path(file).read_bytes(), np.uint8)
    img = cv2.imdecode(raw, cv2.IMREAD_COLOR) if raw.size else None
    if img is None:
        raise ValueError(f"無法讀取圖片 {file}")
    return img


def usable(face):
    # Very small faces do not support meaningful identity or age estimates.
    w, h = face[2:4]
    return min(w, h) >= 48 and np.linalg.norm(face[6:8] - face[4:6]) >= 15


def clipped_box(row, shape):
    x, y, w, h = row[:4]
    left, top = max(0, round(float(x))), max(0, round(float(y)))
    right, bottom = min(shape[1], round(float(x + w))), min(shape[0], round(float(y + h)))
    return [left, top, right, bottom] if left < right and top < bottom else None


class DetectionOnly:
    """No enrollment, alignment, recognition or age network is created here."""

    def __init__(self, backbone, variant, threshold, coreml):
        from experiments.frontier.collect import LOW
        from experiments.frontier.collect import Detector as FaceDetector
        from experiments.frontier.runtime import model_file
        from experiments.single.deploy import artifact

        if not LOW <= threshold <= 1:
            raise ValueError("偵測分數門檻需在 0.05 到 1 之間。")
        if variant == "delta-grid":
            from experiments.universal_delta.face.coordinate.transfer import detector as coordinate_detector

            self.det = coordinate_detector(backbone, coreml)
            self.threshold = threshold
            return
        if variant.startswith("delta-"):
            from experiments.universal_delta.face.deploy import (
                detector as delta_detector,
            )

            self.det = delta_detector(backbone, variant.removeprefix("delta-"), coreml)
            self.threshold = threshold
            return
        if backbone in ("m6m", "m6l"):
            raise ValueError("此骨幹請指定 --variant delta-base、delta-plain、delta-minimax 或 delta-folded。")
        if variant.startswith("selective-"):
            from experiments.selective.deploy import detector as selective_detector

            self.det = selective_detector(backbone, variant.removeprefix("selective-"), coreml)
            self.threshold = threshold
            return
        if backbone in ("m6n", "m6s", "ys05", "ys25", "ys10", "yv2", "slim1"):
            raise ValueError("此骨幹請指定 --variant selective-base、selective-cert、selective-field 或 selective-real。")
        if variant in ("weight-base", "weight-only", "weight-transfer"):
            from experiments.adapt.deploy import detector as adaptive_detector

            arm = {"weight-base": "base", "weight-only": "pure", "weight-transfer": "adapt"}[variant]
            self.det = adaptive_detector(backbone, arm, coreml)
            self.threshold = threshold
            return
        if backbone == "yolo12l":
            raise ValueError("yolo12l 請指定 --variant weight-base、weight-only 或 weight-transfer。")
        if variant in ("l4", "l4-base", "l4-16", "l4-shift"):
            from experiments.l4.deploy import detector as transfer_detector

            arm = {"l4": "zero", "l4-base": "base", "l4-16": "few16", "l4-shift": "shift"}[variant]
            self.det = transfer_detector(backbone, arm, coreml)
            self.threshold = threshold
            return
        if backbone not in ("scrfd34", "scrfd10", "scrfd34plain", "yolo5m", "yolo11s"):
            raise ValueError("此骨幹請指定 L4 或 weight 系列版本，請查看 detect --help。")
        if variant == "budget" or backbone in ("yolo5m", "yolo11s"):
            from experiments.budget.run import LOCK, MODELS
            from experiments.budget.run import detector as budget_detector

            arms = {"yolo5m": "yolo", "scrfd10": "light", "yolo11s": "other", "scrfd34plain": "compact"}
            if backbone not in arms:
                raise ValueError("24G 版請指定 --backbone yolo5m、scrfd10、yolo11s 或 scrfd34plain。")
            if variant not in ("original", "budget"):
                raise ValueError("YOLO 請指定 --variant budget 或 --variant original。")
            key = arms[backbone] if variant == "budget" else backbone
            if not LOCK.is_file() or not MODELS[key].is_file():
                raise ValueError("找不到已凍結的模型或驗證紀錄。請查看 experiments/budget/README.md。")
            self.det = budget_detector(key, coreml)
            self.threshold = threshold
            return
        if variant in ("fixed", "nodistill", "guard"):
            if backbone != "scrfd34plain":
                raise ValueError("感受野與權重對照只適用於 --backbone scrfd34plain。")
            from experiments.colab.controls import detector as control_detector

            self.det = control_detector(variant, coreml)
            self.threshold = threshold
            return
        if variant == "joint":
            if backbone != "scrfd34plain":
                raise ValueError("聯合訓練模型只適用於 --backbone scrfd34plain。")
            from experiments.colab.audit import detector as joint_detector

            self.det = joint_detector(coreml)
            self.threshold = threshold
            return
        if variant in ("robust", "motion", "rank_only", "protected"):
            if backbone != "scrfd34plain":
                raise ValueError("跨域排序只適用於 --backbone scrfd34plain。")
            if variant == "protected":
                from experiments.robust.follow import detector as protected_detector

                self.det = protected_detector(coreml)
            else:
                from experiments.robust.infer import model as rank_detector

                self.det = rank_detector(variant, coreml)
            self.threshold = threshold
            return
        if variant in ("start", "selected", "balanced", "geometry"):
            if backbone != "scrfd34plain":
                raise ValueError("方向修正只適用於 --backbone scrfd34plain。")
            from experiments.direction.followup import detector as directional_detector

            self.det = directional_detector(variant, coreml)
            self.threshold = threshold
            return
        if backbone == "scrfd34plain" and variant not in ("original", "center"):
            raise ValueError("無關鍵點版不支援 folded 與 margin，請查看 detect --help。")
        path = model_file(backbone) if variant == "original" else artifact(backbone, variant)
        if not path.is_file():
            raise ValueError(f"找不到 {path.name}，請先依 experiments/single/README.md 建立模型。")
        self.det = FaceDetector(backbone, 640, coreml, file=path)
        self.threshold = threshold

    def analyze(self, img):
        results = []
        for row in self.det(img):
            if row[-1] < self.threshold:
                continue
            box = clipped_box(row, img.shape)
            if box is not None:
                results.append({"box_xyxy": box, "detection": round(float(row[-1]), 4)})
        return results


class Pipeline:
    def __init__(
        self,
        db_file=DEFAULT_DB,
        crowd=False,
        fp32=False,
        portrait=False,
        native=False,
        frontier=False,
        coreml=False,
        precise_age=False,
        deep_age=False,
    ):
        self.deep_age = None
        if deep_age:
            if any((fp32, portrait, native, frontier, crowd)):
                raise ValueError("--deep-age requires the standard INT8 detector")
            from model import DeepAge
            self.deep_age = DeepAge()
        self.age_fusion = None
        if precise_age and not frontier:
            raise ValueError("請搭配 --frontier 使用 --precise-age。")
        self.frontier = frontier
        self.pool = centroid
        if coreml and not frontier:
            raise ValueError("請搭配 --frontier 使用 --coreml。")
        if sum((native, fp32, portrait, frontier)) > 1 or (crowd and (fp32 or portrait)):
            raise ValueError("--portrait、--fp32 與人群或原生模式無法併用。")
        if frontier:
            from experiments.frontier.cascade import CascadeHeads, joint_template
            from experiments.frontier.pyramid import Pyramid
            from silicon import CloseDetector, SymmetricEncoder

            self.det = Pyramid("large_pair", coreml=coreml) if crowd else CloseDetector()
            self.encoder = SymmetricEncoder()
            self.heads = CascadeHeads(coreml)
            self.pool = joint_template
            if precise_age:
                from experiments.frontier.age_fusion import AgeFusion

                self.age_fusion = AgeFusion(self.heads, coreml)
        elif native:
            from silicon import (
                CloseDetector,
                SiliconHeads,
                SymmetricEncoder,
                WideDetector,
            )

            self.det = WideDetector() if crowd else CloseDetector()
            self.encoder = SymmetricEncoder()
            self.heads = SiliconHeads()
        elif portrait:
            self.det = portrait_detector()
            self.encoder = PortraitEncoder()
            self.heads = PortraitHeads()
        else:
            self.det = Crowd() if crowd else Detector("scrfd" if fp32 else "int8")
            self.encoder = Encoder()
            self.heads = Heads(MODELS / "project_g_fp32.npz") if fp32 else Heads()
        self.path = db_file
        self.db = load_db(db_file, self.heads.version)

    def encode_one(self, img):
        rows = self.det(img)
        if len(rows) != 1 or not usable(rows[0]):
            raise ValueError("每張登錄照片都需要一張清楚、夠大且單獨的人臉。")
        raw = self.encoder(img, rows[0])[0]
        if self.frontier:
            return self.heads.enroll_vector(raw, img, rows[0])
        return self.heads.descriptor(raw)

    def enroll(self, name, files):
        if name in self.db or not name.strip() or len(name) > 48 or not name.isprintable():
            raise ValueError("名稱已存在或無效。若要重新登錄，請先用 forget 移除舊資料。")
        vectors = np.stack([self.encode_one(read_image(file)) for file in files])
        similarities = (
            self.heads.enroll_scores(vectors) if self.frontier else self.heads.compare(vectors, vectors)
        )
        if np.any(similarities[np.triu_indices(len(files), 1)] < self.heads.threshold):
            raise ValueError("登錄照片之間的相似度不足，請確認是否為同一人。")
        self.db[name] = self.pool(vectors)
        save_db(self.path, self.heads.version, self.db, getattr(self.heads, "width", 513))

    def analyze(self, img):
        results = []
        for row in self.det(img):
            box = clipped_box(row, img.shape)
            if box is None:
                continue
            result = {
                "box_xyxy": box,
                "detection": round(float(row[14]), 4),
                "name": None,
                "status": "insufficient_detail",
                "estimated_age": None,
                "age_interval": None,
            }
            results.append(result)
            if not usable(row):
                continue
            features = self.encoder(img, row)
            v = features[0]
            age_head = self.deep_age or self.heads
            age = float(age_head.estimate(*features))
            r = age_head.radius
            if self.deep_age:
                result["age_model"] = "residual_mlp"
            if self.age_fusion is not None:
                age = self.age_fusion(img, row, age)
                r = self.age_fusion.radius
                result["age_model"] = "native+mivolo_v2"
            result.update(
                estimated_age=round(age, 1),
                age_interval=[max(0, int(np.floor(age - r))), min(110, int(np.ceil(age + r)))],
                eye_distance_px=round(float(np.linalg.norm(row[6:8] - row[4:6])), 1),
                status="no_gallery",
            )
            if self.db:
                gallery = np.stack(list(self.db.values()))
                if self.frontier:
                    sims, used = self.heads.rank(v, img, row, gallery)
                    result["r100_used"] = used
                else:
                    probe = self.heads.descriptor(v)
                    sims = self.heads.compare(probe, gallery)[0]
                best = int(sims.argmax())
                if sims[best] >= self.heads.threshold:
                    result.update(name=list(self.db)[best], status="matched")
                else:
                    result["status"] = "unknown"
        return results


def draw(img, results):
    from PIL import Image, ImageDraw, ImageFont

    canvas = Image.fromarray(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))
    brush = ImageDraw.Draw(canvas)
    size = max(14, min(26, img.shape[1] // 42))
    try:
        font = ImageFont.truetype("msjh.ttc" if os.name == "nt" else "/System/Library/Fonts/STHeiti Medium.ttc", size)
    except OSError:
        font = ImageFont.load_default(size=size)
    for r in results:
        left, top, right, bottom = r["box_xyxy"]
        color = "#65e1b6" if r.get("name") else "#ffcf76"
        brush.rectangle((left, top, right - 1, bottom - 1), outline=color, width=2)
        if r.get("estimated_age") is None:
            continue
        lo, hi = r["age_interval"]
        label = (
            r["name"] or ("Unknown" if r["status"] == "unknown" else "Face")
        ) + f"   ~{r['estimated_age']:.0f}  [{lo}-{hi}]"
        width = int(brush.textlength(label, font=font)) + 12
        ty = max(0, top - size - 12)
        tx = max(0, min(left, img.shape[1] - width))
        brush.rectangle((tx, ty, tx + width, ty + size + 10), fill=color)
        brush.text((tx + 5, ty + 2), label, font=font, fill="#102531")
    return cv2.cvtColor(np.asarray(canvas), cv2.COLOR_RGB2BGR)


def live(pipe, index):
    cap = cv2.VideoCapture(index)
    try:
        if not cap.isOpened():
            raise ValueError("無法開啟相機，請檢查裝置編號和相機權限。")
        while True:
            ok, frame = cap.read()
            if not ok:
                raise ValueError("無法取得影像。")
            result = pipe.analyze(frame)
            cv2.imshow("Project G | Esc to exit", draw(frame, result))
            if cv2.waitKey(1) & 255 in (27, ord("q")):
                break
            if cv2.getWindowProperty("Project G | Esc to exit", cv2.WND_PROP_VISIBLE) < 1:
                break
    finally:
        cap.release()
        cv2.destroyAllWindows()


def demo_frames(portrait=False):
    from dataset import decode, images
    from engine import DATA
    from protocol import trials

    # Temporary one-person gallery using the first enrolled subject of the first test fold.
    cache = "portraits.npz" if portrait else "features_int8.npz"
    with np.load(DATA / cache) as data:
        ids = data["ids"]
    e, q, labels = list(trials(ids))[1]
    known = q[labels == 0][0]
    unknown = q[labels < 0][0]
    ix = {*e[0], known, unknown}
    frames = {}
    for i, (_, _, raw) in enumerate(images()):
        if i in ix:
            frames[i] = decode(raw)
        if len(frames) == len(ix):
            break
    return [frames[j] for j in e[0]], frames[known], frames[unknown]


def demo(pipe):
    enrollment, known, unknown = demo_frames(isinstance(pipe.heads, PortraitHeads))
    pipe.db = {"Demo": pipe.pool(np.stack([pipe.encode_one(frame) for frame in enrollment]))}
    return {
        "enrolled_probe": pipe.analyze(known),
        "unregistered_probe": pipe.analyze(unknown),
    }


def scan_photo(pipe, args):
    img = read_image(args.photo)
    result = pipe.analyze(img)
    if args.out:
        rendered = draw(img, result)
        ok, data = cv2.imencode(args.out.suffix, rendered)
        if not ok:
            raise ValueError("無法編碼輸出圖片。")
        with args.out.open("xb") as out:
            out.write(data.tobytes())
    return result


def main():
    p = argparse.ArgumentParser(description="Project G • 本機人臉辨識與外觀年齡估計")
    p.add_argument("--db", type=Path, help="本機名單路徑")
    modes = p.add_mutually_exclusive_group()
    modes.add_argument("--frontier", action="store_true", help="實驗模式，必要時用 R100 重新比對")
    p.add_argument("--precise-age", action="store_true", help="選用原生估齡與 MiVOLO v2 雙模型融合")
    p.add_argument("--coreml", action="store_true", help="用 Core ML 加速 --frontier 或 detect")
    modes.add_argument("--native", action="store_true", help="Apple Silicon 原生辨識與估齡")
    modes.add_argument("--portrait", action="store_true", help="近距離人像，辨識與估齡共用網路")
    modes.add_argument("--deep-age", action="store_true", help="Use the course residual age MLP")
    modes.add_argument("--fp32", action="store_true", help="使用全精度偵測與對應的名單")
    sub = p.add_subparsers(dest="command", required=True)
    register = sub.add_parser("enroll", help="登錄已同意的對象，建議三張不同照片")
    register.add_argument("name")
    register.add_argument("photos", nargs="+", type=Path)
    forget = sub.add_parser("forget", help="移除一個登錄名稱")
    forget.add_argument("name")
    scan = sub.add_parser("scan", help="分析單張或多人照片")
    scan.add_argument("photo", type=Path)
    scan.add_argument("--out", type=Path, help="另存標註照片")
    scan.add_argument(
        "--crowd", action="store_true", help="人群偵測（一般模式雙尺寸，原生模式自動選尺寸）"
    )
    cam = sub.add_parser("live", help="開啟本機鏡頭，按 Esc 離開")
    cam.add_argument("--crowd", action="store_true", help="使用人群偵測器")
    cam.add_argument("--camera", type=int, default=0)
    sub.add_parser("demo", help="用本機測試集展示已登錄者和陌生人")
    detect = sub.add_parser("detect", help="單次 640×640 多人偵測，不讀取名單，也不執行辨識和估齡")
    source = detect.add_mutually_exclusive_group(required=True)
    source.add_argument("photo", nargs="?", type=Path)
    source.add_argument("--camera", type=int, help="開啟指定的相機，按 Esc 離開")
    detect.add_argument("--out", type=Path, help="另存標註照片")
    detect.add_argument(
        "--backbone",
        choices=(
            "scrfd34", "scrfd10", "scrfd34plain", "yolo5m", "yolo11s",
            "m6n", "m6s", "m6m", "m6l", "ys05", "ys25", "ys10", "yv2", "slim1",
            "scrfd05", "scrfd25", "scrfd1g", "scrfd05plain", "yolo8n", "yolo11n",
            "yolo11m", "yolo12s", "yolo12m", "yolo12l", "y7s", "y7", "y5p", "y5n", "y5s", "yunet", "retina50",
        ),
        default=None,
    )
    detect.add_argument(
        "--variant",
        choices=(
            "l4",
            "delta-base",
            "delta-plain",
            "delta-minimax",
            "delta-folded",
            "delta-grid",
            "selective-base",
            "selective-cert",
            "selective-field",
            "selective-real",
            "weight-base",
            "weight-only",
            "weight-transfer",
            "l4-base",
            "l4-16",
            "l4-shift",
            "budget",
            "center",
            "original",
            "folded",
            "margin",
            "start",
            "geometry",
            "selected",
            "balanced",
            "motion",
            "rank_only",
            "robust",
            "protected",
            "joint",
            "fixed",
            "nodistill",
            "guard",
        ),
        default=None,
    )
    detect.add_argument("--threshold", type=float, default=0.5, help="顯示門檻，預設 0.5")
    detect.add_argument("--box-rule", type=Path, help="使用 calibrate-boxes 建立的本機框校準，會自動選用規則中的骨幹")
    calibrate = sub.add_parser("calibrate-boxes", help="用少量標註估計本機偵測框的中心和尺寸校準量")
    calibrate.add_argument("manifest", type=Path, help="每行一筆 JSON，包含 image 與 boxes_xywh")
    calibrate.add_argument("--backbone", default="scrfd34", help="delta-base 所支援的骨幹")
    calibrate.add_argument("--method", choices=("direct", "presence", "projection", "certified"), default="direct")
    calibrate.add_argument("--out", type=Path, required=True, help="新的本機 JSON 規則檔")
    args = p.parse_args()
    try:
        if args.command == "calibrate-boxes":
            from experiments.universal_delta.face.box_rule import fit

            if any((args.frontier, args.portrait, args.native, args.fp32, args.deep_age, args.precise_age, args.db)):
                p.error("calibrate-boxes 只接受 --coreml 及其子命令選項。")
            result = fit(args.manifest, args.out, args.backbone, args.method, read_image, args.coreml)
        elif args.command == "detect":
            if any((args.frontier, args.portrait, args.native, args.fp32, args.deep_age, args.precise_age, args.db)):
                p.error("detect 只支援 --coreml 及其子命令選項。")
            if args.camera is not None and args.out:
                p.error("--out 只適用於照片。")
            rule = None
            if args.box_rule:
                from experiments.universal_delta.face import box_rule

                rule = box_rule.load(args.box_rule, args.backbone, args.variant)
                args.backbone, args.variant = rule["backbone"], rule["variant"]
            detection = DetectionOnly(args.backbone or "scrfd34", args.variant or "center", args.threshold, args.coreml)
            if rule is not None:
                detection.det = box_rule.adapt(detection.det, rule)
            if args.camera is not None:
                return live(detection, args.camera)
            result = scan_photo(detection, args)
        elif args.command == "demo":
            with tempfile.TemporaryDirectory() as tmp:
                result = demo(
                    Pipeline(
                        Path(tmp) / "temporary.npz",
                        fp32=args.fp32,
                        deep_age=args.deep_age,
                        portrait=args.portrait,
                        native=args.native,
                        frontier=args.frontier,
                        coreml=args.coreml,
                        precise_age=args.precise_age,
                    )
                )
        else:
            name = DEFAULT_DB.name
            if args.frontier:
                name = "gallery_frontier.npz"
            elif args.native:
                name = "gallery_silicon.npz"
            elif args.portrait:
                name = "gallery_portrait.npz"
            elif args.fp32:
                name = "gallery_fp32.npz"
            db_file = args.db or PRIVATE / name
            pipe = Pipeline(
                db_file,
                crowd=getattr(args, "crowd", False),
                fp32=args.fp32,
                deep_age=args.deep_age,
                portrait=args.portrait,
                native=args.native,
                frontier=args.frontier,
                coreml=args.coreml,
                precise_age=args.precise_age,
            )
            if args.command == "enroll":
                pipe.enroll(args.name, args.photos)
                result = {"enrolled": args.name, "samples": len(args.photos)}
            elif args.command == "forget":
                if args.name not in pipe.db:
                    raise ValueError("找不到此名稱。")
                del pipe.db[args.name]
                save_db(pipe.path, pipe.heads.version, pipe.db, getattr(pipe.heads, "width", 513))
                result = {"removed": args.name}
            elif args.command == "live":
                return live(pipe, args.camera)
            else:
                result = scan_photo(pipe, args)
        print(json.dumps(result, ensure_ascii=False, indent=2))
    except (ValueError, OSError, RuntimeError, cv2.error) as error:
        p.error(str(error))


if __name__ == "__main__":
    main()
