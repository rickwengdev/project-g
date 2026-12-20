"""Retrospective sensitivity analysis, not a new blind run or a selection protocol.

Rotate all sources at a matched 64+64 training images. Replay each source's
fixed rule at every destination. Includes the diagonal and the pruned parent
as labeled controls. Exclude both from the unseen-family estimand.
"""

import json
import os
import sys
from collections import defaultdict
from time import perf_counter, sleep

import numpy as np

from experiments.robust.data import digest

from .build import verify
from .capture import dest, load
from .common import OUT, ROOT, ZERO, development, examples, finish, save
from .evaluate import measure
from .novel import ground_truth as fddb
from .panels import ground_truth
from .registry import ADAPTERS, FILES, LOCK, family

ROT = ROOT / "rotation"
ORDER = sorted(k for k in FILES if k != "y5p") + ["y5p"]


def fit_sources():
    import torch

    from .fit import run

    torch.set_num_threads(1)
    imgs = list(development("fit", 64))
    if len(imgs) != 128:
        raise ValueError("development size")
    for k in ORDER:
        folder = ROT / k
        folder.mkdir(exist_ok=True, parents=True)
        if (folder / "fit.json").exists():
            continue
        print("begin", k, flush=True)
        a = ADAPTERS[k]
        net = a.capture(k, True, path=FILES[k])
        tab = defaultdict(list)
        for d, _, im, (gt, valid) in imgs:
            z = a.replay(k, net(im), ZERO)
            tab[d].append(examples(finish(z), gt, valid))
        del net
        np.savez_compressed(
            folder / "anonymous.npz", **{d: np.concatenate(x) for d, x in tab.items()}
        )
        run(folder, "cpu")
        os.replace(folder / "result.json", folder / "fit.json")
        print("fitted", k, flush=True)


def evaluate_pairs(wait):
    imgs = {"ufdd": ground_truth("ufdd"), "oi": ground_truth("oi"), "fddb256": fddb()}
    todo = {(k, s) for k in ORDER for s in imgs}
    output = {s: {} for s in imgs}
    idx = {}
    start = perf_counter()
    while todo:
        progress = False
        for k, s in sorted(todo):
            if not dest(k, s).with_suffix(".ok").exists():
                continue
            gt = imgs[s]
            a = ADAPTERS[k]
            f = ROT / "tables" / f"{s}_{k}.json"
            if f.exists():
                ready = json.loads(f.read_text())
            else:
                ready = {}
            now = [
                key
                for key in ORDER
                if key not in ready and (ROT / key / "fit.json").exists()
            ]
            if now:
                counter, _, _ = load(k, s)
                if "base" not in ready:
                    original = {
                        n: finish(a.replay(k, x, ZERO))[:, :5]
                        for n, x in counter.items()
                    }
                    ready["base"] = float(measure(original, gt)[0])
                for key in now:
                    t = json.loads((ROT / key / "fit.json").read_text())["rules"][
                        "zero"
                    ]["theta"]
                    idx[key] = t
                    pred = {
                        n: finish(a.replay(k, x, np.asarray(t)))[:, :5]
                        for n, x in counter.items()
                    }
                    ready[key] = float((measure(pred, gt)[0] - ready["base"]) * 100)
                print(
                    "table",
                    s,
                    k,
                    len(ready) - 1,
                    round(perf_counter() - start),
                    flush=True,
                )
                save(f, ready)
                progress = True
            if all(key in ready for key in ORDER):
                output[s][k] = ready
                todo.remove((k, s))
        if todo and not progress:
            if not wait:
                raise ValueError("Missing results")
            sleep(5)
    cut = [k for k in ORDER if k != "y5p"]
    fam = sorted({family(k) for k in cut})
    groups = {g: [k for k in cut if family(k) == g] for g in fam}
    summary = {}
    for s in imgs:
        t = output[s]
        family_matrix = {
            source: {
                target: float(
                    np.mean([t[j][i] for i in groups[source] for j in groups[target]])
                )
                for target in fam
            }
            for source in fam
        }
        off = [family_matrix[a][b] for a in fam for b in fam if a != b]
        other = [t[j][i] for i in cut for j in cut if family(i) == family(j) and i != j]
        summary[s] = {
            "family_delta_pp": family_matrix,
            "cross_family_pp": float(np.mean(off)),
            "positive_pairs": sum(v > 0 for v in off),
            "n": len(off),
            "same_family_other_weight_pp": float(np.mean(other)),
            "self_pp": float(np.mean([t[k][k] for k in cut])),
        }
    coef = {
        key: json.loads((ROT / key / "fit.json").read_text())["rules"]["zero"]["theta"]
        for key in ORDER
    }
    save(
        OUT / "rotation.json",
        {
            "description": "Exploratory. Rows of deltas are targets, inner keys sources. Base is AP50 fraction. Summary family matrix has outer sources and inner targets. No model selection.",
            "lock": digest(LOCK),
            "fit_images_per_source": 128,
            "sources": ORDER,
            "theta": coef,
            "deltas": output,
            "aggregate": summary,
        },
    )


if __name__ == "__main__":
    verify()
    if sys.argv[1] == "fit":
        fit_sources()
    elif sys.argv[1] == "score":
        evaluate_pairs("--wait" in sys.argv)
