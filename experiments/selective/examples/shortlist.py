"""Find public group-event candidates using only size and paired development outcomes."""

import argparse
from pathlib import Path
from zipfile import ZipFile

import numpy as np

from experiments.selective.explore import warm
from experiments.single.dataset import VAL

from .core import EVENTS, METHODS, PRIVATE, evaluate_image, load


def candidates():
    gt, all_pred, cut, _ = load()
    wh = warm.shapes()
    for k, (b, v) in gt.items():
        if (
            int(k.split("--")[0]) not in EVENTS
            or not 12 <= v.sum() <= 200
            or min(wh[k]) < 475
        ):
            continue
        if b[:, 2:].max() > 74 or (b[:, 2:].prod(1).max() / np.prod(wh[k])) > 0.004:
            continue
        tiny, degree, x = evaluate_image(k, gt, all_pred, cut)
        a, m, d = [x[z][-1]["0.1"][0] for z in METHODS]
        hit = x[METHODS[2]][4]
        ov = np.zeros(len(v))
        ov[d] = x[METHODS[2]][3][hit[d]]
        clear = d & ~a & tiny & m & (ov >= 0.65) & (b[:, 2:].min(1) >= 8)
        yield {
            "id": k,
            "n": int(v.sum()),
            "max": int(b[:, 2:].max()),
            "median": int(np.median(b[v, 2:].min(1))),
            "tiny": int(tiny.sum()),
            "clear": int(clear.sum()),
            "tp": [int(u.sum()) for u in [a, m, d]],
            "dy": int(d.sum() - a.sum()),
            "dv": int(d.sum() - m.sum()),
            "near": int((degree > 0).sum()),
            "near_rec": int(((degree > 0) & d & ~a).sum()),
            "fail": int((m & ~d).sum()),
            "lost": int((a & ~d).sum()),
            "fp": [x[z][-1]["0.1"][1] for z in METHODS],
        }


def extract(keys):
    folder = PRIVATE / "wider_preview"
    folder.mkdir(parents=True, exist_ok=True)
    with ZipFile(VAL) as z:
        for k in keys:
            if (
                k.split("/")[0].split("--")[0].isdigit()
                and int(k.split("--")[0]) in EVENTS
                and Path(k).suffix == ".jpg"
            ):
                data = z.read("WIDER_val/images/" + k)
                (folder / Path(k).name).write_bytes(data)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--preview", nargs="+")
    opt = p.parse_args()
    if opt.preview:
        extract(opt.preview)
    else:
        rows = list(candidates())
        filters = [
            ("tiny", lambda r: r["clear"] >= 2, lambda r: (r["clear"], r["dy"])),
            (
                "typical",
                lambda r: 15 <= r["n"] <= 35 and r["median"] > 14,
                lambda r: (-abs(r["n"] - 24), r["tp"][2]),
            ),
            (
                "counter",
                lambda r: r["fail"] > 0 or r["lost"] > 0,
                lambda r: (-r["dv"], r["lost"], r["fail"]),
            ),
            ("near", lambda r: r["n"] <= 125, lambda r: (r["near_rec"], r["near"])),
            (
                "sports",
                lambda r: int(r["id"].split("--")[0]) > 25,
                lambda r: (r["dy"], r["clear"]),
            ),
        ]
        for tag, sel, score in filters:
            print(tag)
            for r in sorted(filter(sel, rows), key=score, reverse=True)[:8]:
                print(r)
