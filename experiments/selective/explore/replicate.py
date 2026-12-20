"""Out-of-frame forecast verification for the post-hoc reference correction."""

from __future__ import annotations

import hashlib
import json
from time import perf_counter
from zipfile import ZipFile

import numpy as np

from dataset import decode
from experiments.l4.common import finish
from experiments.single import dataset as ds

from .. import models
from ..common import ROOT, digest, save
from ..reserve import statistics as st
from . import compare
from . import transfer as exp

WORK = ROOT / "explore/repeat"
REPORT = exp.REPORT
LOCK = REPORT / "out_of_frame.json"


def frames():
    ids = ds.names("dev")[192:704]
    if len(set(ids)) != 512 or set(ds.names("fit")[:320]) & set(ids):
        raise ValueError("Split overlap")
    return ids


def seal():
    if LOCK.exists() or WORK.exists():
        raise FileExistsError(LOCK)
    rules = json.loads((REPORT / "rules.json").read_text())
    ids = frames()
    with ZipFile(ds.TRAIN) as z:
        all_ids = ids + ds.names("fit")[:320]
        hashes = [
            hashlib.sha256(z.read("WIDER_train/images/" + name)).hexdigest()
            for name in all_ids
        ]
        if len(set(hashes)) != 832:
            raise ValueError("Exact file overlap")
    save(
        LOCK,
        {
            "questions": "How well can the absolute offset (in original image pixels) be predicted on distinct WIDER training photographs by a reference bank without the target family?",
            "models": sorted(set(rules["models"]) - {"y5p"}),
            "study": "Exploratory out-of-frame test. The frames are previously seen public training-split data, never an external blind test.",
            "model_controls": list(exp.ORDER),
            "n": len(ids),
            "prior_labelled": 160,
            "prior_unlabelled": 160,
            "ids": hashlib.sha256("\n".join(ids).encode()).hexdigest(),
            "rules": digest(REPORT / "rules.json"),
            "script": digest(__file__),
            "source": digest(exp.__file__),
            "primary": "Signed error RMSE in pixels averaged equally by family (weights within family), on medians for matched faces at >=0.4 confidence. Also raw and relative R2. AP50 and AP75 control comparisons preserve every candidate score.",
        },
    )


def score(k, ids, r):
    f = WORK / (k + ".npz")
    if not f.exists():
        if digest(models.FILES[k]) != r["weights"]:
            raise ValueError(k)
        net = models.capture(k, models.FILES[k])
        t = perf_counter()
        pred = {}
        with ZipFile(ds.TRAIN) as z:
            for key in ids:
                im = decode(z.read("WIDER_train/images/" + key))
                p = finish(models.replay(k, net(im)))
                pred[key] = p[:, :5]
        compare.store(f, pred)
        f.with_suffix(".ok").write_text(digest(LOCK) + digest(f))
        print("captured", k, round(perf_counter() - t, 2), flush=True)
        del net
    if f.with_suffix(".ok").read_text() != digest(LOCK) + digest(f):
        raise ValueError(k)
    pred = compare.read(f)
    if list(pred) != ids:
        raise ValueError("Incomplete set")
    labels = ds.labels()
    pairs = [
        (i, p[(p[:, 4] >= 0.4) & (p[:, 2:4] >= 1.0).all(1)]) for i, p in pred.items()
    ]
    truth = exp.supervised(pairs, labels)
    gt = {}
    for i in ids:
        b = labels[i]
        b = b[(b[:, 2:4] > 0).all(1)]
        gt[i] = (b[:, :4], b[:, 4] == 0)
    rows = {}
    for a in exp.ORDER:
        q = {i: exp.translate(p, r, a) for i, p in pred.items()}
        rows[a] = [float(st.measure(q, gt, cut=z)[0]) for z in (0.50, 0.75)]
    return {"truth": truth, "ap": rows, "sha": digest(f)}


def run():
    plan = json.loads(LOCK.read_text())
    if (
        plan["script"] != digest(__file__)
        or plan["source"] != digest(exp.__file__)
        or plan["rules"] != digest(REPORT / "rules.json")
    ):
        raise ValueError("Plan drift")
    rules = json.loads((REPORT / "rules.json").read_text())["models"]
    keys = plan["models"]
    ids = frames()
    if plan["ids"] != hashlib.sha256("\n".join(ids).encode()).hexdigest():
        raise ValueError("Sample drift")
    fam = {k: r["family"] for k, r in rules.items()}
    status = {}
    for k in keys:
        status[k] = score(k, ids, rules[k])
        save(WORK / (k + ".json"), status[k])

    def avg(z):
        return st.balanced(dict(zip(keys, z, strict=True)), keys, fam)

    target = np.array([status[k]["truth"]["shift"] for k in keys])
    report = {}
    for a in exp.ORDER:
        v = np.array([status[k]["ap"][a] for k in keys])
        row = {"weighted_ap": avg(v).tolist()}
        if a != "by_size":
            y = np.array([rules[k][a] for k in keys])
            err = y - target
            row.update(
                rmse=np.sqrt(avg(err**2)).tolist(),
                r2=(1 - avg(err**2) / avg(target**2)).tolist(),
                relative_r2=(
                    1 - avg((err - avg(err)) ** 2) / avg((target - avg(target)) ** 2)
                ).tolist(),
                signs=(target * y > 0).sum(0).tolist(),
            )
        report[a] = row
        print(a, row, flush=True)
    save(
        REPORT / "replication.json",
        {"lock": digest(LOCK), "summary": report, "models": status},
    )


if __name__ == "__main__":
    if not LOCK.exists():
        seal()
    run()
