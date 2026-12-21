"""Rebuild six visually screened WIDER val examples. No photo is exported.

From the repository root, use:

    .venv/bin/python -m experiments.selective.examples.generate
    .venv/bin/python -m experiments.selective.examples.generate \
        --candidate mine=data/selective/explore/mine.npz --filename with_mine
    .venv/bin/python -m unittest experiments.selective.examples.test_gallery

Use compare.store for new predictions, including all 3,226 WIDER image IDs.
The script recalculates each additional method's full development-set cutoffs.
Selection is intentionally conditioned on known outcomes and visual review.
Differences in this gallery cannot estimate performance on an unseen sample.

For current methods, apply score > cutoffs[method][budget] to pred[method].
The stored status remains valid for every retained score prefix. Ground-truth
hit indices use the 0.1 budget. hit_any_score indexes unfiltered detections.
Focus coordinates retain context around the annotated targets, in source pixels.
"""

import argparse
import json
import re
from io import BytesIO
from zipfile import ZipFile

import numpy as np
from PIL import Image

from experiments.selective.common import digest
from experiments.single.dataset import VAL

from .core import BUDGETS, CUTS, METHODS, PRIVATE, REPORT, evaluate_image, load, sha

# Manually screened, fixed examples. New methods never change the selected IDs.
PICKS = [
    (
        "35--Basketball/35_Basketball_basketballgame_ball_35_689.jpg",
        "3bed33d9dae3f93e701f28845bdad63856635e563ebc25ffebc5333f91f7da2e",
        "tiny_1",
        "罰球線後方的看台",
        "看台上的微小臉是主要差異。兩種融合都找回部分單次偵測漏掉的臉，標準投票比動態融合多命中一張。",
        [137, 158],
    ),
    (
        "35--Basketball/35_Basketball_basketballgame_ball_35_287.jpg",
        "9a202c089947cbbed5fd25df2d3f826abeec267878f557ab0462baa16a26d635",
        "tiny_2",
        "籃框後方的觀眾",
        "42 個有效框的短邊都小於 16 像素。灰色忽略框不參與召回分母，命中這些框也不計誤報。",
        [128, 122],
    ),
    (
        "0--Parade/0_Parade_marchingband_1_620.jpg",
        "c711b5987f809b6532c251397831a34df667c0e421307f86e86eb240a0d9a715",
        "typical",
        "行進樂隊列隊",
        "前後排距離不同，部分樂手受到帽沿與樂器遮擋。兩種融合都只比單次偵測多命中一張。",
        [0],
    ),
    (
        "21--Festival/21_Festival_Festival_21_42.jpg",
        "f7e5c647f34692d02e86c2d1c2780f8de1a90b36ffa4258b0a4666454e09b260",
        "counterexample",
        "節慶街道的密集人潮",
        "標準投票命中 62 張臉，動態融合命中 54 張。放大左下的人群，可查看投票保留而動態融合漏掉的框。",
        [13, 21, 28],
    ),
    (
        "36--Football/36_Football_Football_36_157.jpg",
        "a0d158731f742047ad1909f63c2f3d860f6d2cfeea07f10a0a3c3a4d47bc63d2",
        "neighbors",
        "球場後方的相鄰人臉",
        "場邊看台共有 42 張符合近鄰定義的有效臉。動態融合找回其中 5 張單次偵測漏掉的臉，整張圖也多了一個誤報。",
        [13],
    ),
    (
        "36--Football/36_Football_americanfootball_ball_36_6.jpg",
        "8a10904df973f8defa50e37d3abd59df2e099cf55ca8d467600a827a4c8f1ca0",
        "sport_loss",
        "邊線旁的觀眾",
        "單次偵測命中 27 張臉，兩種融合都只命中 26 張。這一張保留了融合反而漏檢的實例。",
        [27],
    ),
]


def prediction_rows(data):
    x, s, j, ov, _, _ = data
    out = []
    for r, row in enumerate(x):
        status = ("fp", "tp", "ignore")[int(s[r])]
        kind = None
        if status == "fp":
            kind = (
                "duplicate"
                if ov[r] >= 0.5
                else "localization"
                if ov[r] >= 0.1
                else "background"
            )
        out.append(
            {
                "index": r,
                "xywhscore": row.astype("d").tolist(),
                "status": status,
                "gt": int(j[r]) if s[r] else None,
                "best_gt": int(j[r]) if ov[r] > 0 else None,
                "iou": float(ov[r]),
                "fp_kind": kind,
            }
        )
    return out


def difference(baseline, current, tiny, near):
    return {
        "rescued": np.flatnonzero(current & ~baseline).tolist(),
        "lost": np.flatnonzero(baseline & ~current).tolist(),
        "tiny_rescued": np.flatnonzero(current & ~baseline & tiny).tolist(),
        "near_rescued": np.flatnonzero(current & ~baseline & near).tolist(),
        "net_tp": int(current.sum() - baseline.sum()),
    }


def crop(b, ids, wh):
    lo = b[ids, :2].min(0)
    hi = (b[ids, :2] + b[ids, 2:]).max(0)
    size = np.minimum(np.maximum([320, 210], np.ceil((hi - lo) + [144, 120])), wh)
    start = np.clip(np.round((lo + hi - size) / 2), 0, wh - size)
    return np.r_[start, size].astype(int).tolist()


def record(source, archive, gt, pred, cut):
    k, h, role, title, caption, anchors = source
    member = "WIDER_val/images/" + k
    raw = archive.read(member)
    if sha(raw) != h:
        raise ValueError("The inspected image has changed")
    with Image.open(BytesIO(raw)) as im:
        wh = list(im.size)
        if im.getexif().get(274, 1) != 1:
            raise ValueError("Expected unrotated original")
    b, v = gt[k]
    tiny, degree, paired = evaluate_image(k, gt, pred, cut)
    method_rows = {m: prediction_rows(data) for m, data in paired.items()}
    points = {}
    contrasts = {}
    for budget in BUDGETS:
        point = {}
        for m, data in paired.items():
            ok, false, ignore = data[-1][budget]
            point[m] = {
                "tp": int(ok.sum()),
                "fp": false,
                "ignore": ignore,
                "tp_gt": np.flatnonzero(ok).tolist(),
                "miss_gt": np.flatnonzero(v & ~ok).tolist(),
            }
        points[budget] = point
        contrasts[budget] = {}
        for a in paired:
            for ref in METHODS:
                if a == ref:
                    continue
                contrasts[budget][a + "_vs_" + ref] = difference(
                    paired[ref][-1][budget][0],
                    paired[a][-1][budget][0],
                    tiny,
                    degree > 0,
                )
    truth = []
    for i, row in enumerate(b):
        all_hits = {
            m: (int(data[4][i]) if data[4][i] >= 0 else None)
            for m, data in paired.items()
        }
        hit = {
            m: (ix if paired[m][-1]["0.1"][0][i] else None)
            for m, ix in all_hits.items()
        }
        truth.append(
            {
                "index": i,
                "xywh": row.tolist(),
                "valid": bool(v[i]),
                "tiny": bool(tiny[i]),
                "near": bool(degree[i]),
                "neighbors": int(degree[i]),
                "hit": hit,
                "hit_any_score": all_hits,
            }
        )
    main = contrasts["0.1"]
    ref = main["quartet_dynamic_vs_y7"]
    if role.startswith("tiny"):
        for i in anchors:
            h0 = truth[i]["hit"]
            if (
                not tiny[i]
                or min(row for row in b[i, 2:]) < 8
                or h0["y7"] is not None
                or h0["quartet_vote"] is None
                or h0["quartet_dynamic"] is None
                or method_rows["quartet_dynamic"][h0["quartet_dynamic"]]["iou"] < 0.65
            ):
                raise ValueError("Lost a paired tiny-face example")
    elif role == "counterexample":
        if not set(anchors).issubset(main["quartet_dynamic_vs_quartet_vote"]["lost"]):
            raise ValueError("Counterexample no longer valid")
    elif role == "sport_loss":
        if not set(anchors).issubset(ref["lost"]):
            raise ValueError("Original method no longer wins here")
    elif role == "neighbors" and not set(anchors).issubset(ref["near_rescued"]):
        raise ValueError("Missing neighbor example")
    return {
        "id": k,
        "zip_member": member,
        "sha256": h,
        "wh": wh,
        "title": title,
        "caption": caption,
        "role": role,
        "focus_gt": anchors,
        "focus_xywh": crop(b, anchors, np.asarray(wh)),
        "valid_faces": int(v.sum()),
        "ignored_faces": int((~v).sum()),
        "tiny_faces": int(tiny.sum()),
        "near_faces": int((degree > 0).sum()),
        "gt": truth,
        "pred": method_rows,
        "by_budget": points,
        "differences": contrasts,
        "rescued": ref["rescued"],
        "lost": ref["lost"],
    }


def run(extra=(), filename="examples"):
    if not re.fullmatch("[a-zA-Z0-9_-]+", filename) or (
        extra and filename == "examples"
    ):
        raise ValueError("Choose a distinct output name for additional methods")
    gt, pred, cut, meta = load(extra)
    with ZipFile(VAL) as archive:
        items = [record(source, archive, gt, pred, cut) for source in PICKS]
    info = {
        "schema": "wider.gallery.1",
        "source": "data/val.zip",
        "split": "WIDER validation Hard",
        "cutoffs": cut,
        "inputs": meta,
        "cutoffs_sha256": digest(CUTS),
        "budgets": list(BUDGETS),
        "default_budget": "0.1",
        "methods": list(pred),
        "iou": 0.5,
        "inclusive_endpoints": True,
        "filter": "score > cut. Tied scores at the boundary are excluded. Null means accept all.",
        "indexing": "zero-based raw ground-truth row and score-sorted detection row within each image",
        "selection_note": "人工檢視並依已知結果挑選的六個開發集案例，包含改善及退步。門檻取自全驗證集，個案不代表整體效能。",
        "examples": items,
    }
    raw = (
        json.dumps(
            info, ensure_ascii=False, separators=(",", ":"), allow_nan=False
        ).encode()
        + b"\n"
    )
    for root in (REPORT, PRIVATE):
        root.mkdir(parents=True, exist_ok=True)
        tmp = root / (filename + ".json.tmp")
        tmp.write_bytes(raw)
        tmp.replace(root / (filename + ".json"))
    print(filename, len(raw), sha(raw))
    for ex in items:
        print(
            ex["id"],
            ex["focus_xywh"],
            [(x["tp"], x["fp"]) for x in ex["by_budget"]["0.1"].values()],
        )
    return info


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--candidate", action="append", dest="extra", default=[])
    cli.add_argument("--filename", default="examples")
    run(**vars(cli.parse_args()))
