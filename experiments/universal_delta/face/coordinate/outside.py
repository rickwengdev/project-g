"""Evaluate the 640-coordinate compiler and the projected mean on reused cohorts."""

from __future__ import annotations

import gc
import subprocess
import sys
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter

import numpy as np

from experiments.l4.common import finish
from experiments.selective import models
from experiments.selective.public import pg_models as pg

from ...common import digest, read, save
from .. import calibrate as cal
from .. import external as ext
from .. import fewshot, score
from . import layout, prepare, transfer

HERE = Path(__file__).resolve().parent
PLAN = HERE / "outside_plan.json"
LOCK = prepare.REPORT / "outside_lock.json"
FOLDER = prepare.WORK / "outside"
STAGES = ("primary", "confirm")
PROJECTED = ("average", "relocated")
DEPLOY = ("base", "folded", *PROJECTED)
BUDGETS = (16, 64)


def config():
    return {
        "plan": read(PLAN),
        "script": digest(__file__),
        "transfer": digest(transfer.__file__),
        "coordinate": digest(prepare.LOCK),
        "heads": digest(cal.LOCK),
        "source": digest(fewshot.PIN),
        "original": {s: digest(ext.REPORT / (s + ".json")) for s in STAGES},
        "archives": {s: digest(ext.REPORT / (s + "_inference.json")) for s in STAGES},
    }


def path(k, a, r, s):
    if a not in PROJECTED or s not in ext.SPLITS or k not in cal.KEYS:
        raise KeyError("Unrecognized output")
    return FOLDER / r.stage / f"{k}_{a}_{s}.npz"


def ready(p):
    mark = p.with_suffix(".ok")
    if not mark.exists():
        return False
    if not p.exists() or mark.read_text() != digest(LOCK) + digest(p):
        raise ValueError("Archive changed")
    return True


def fetch(k, a, r, s):
    if a in ("base", "folded"):
        return ext.load(r, k, s, a)
    p = path(k, a, r, s)
    if not ready(p):
        raise FileNotFoundError(p)
    return ext.compare.read(p)


def record(p, preds):
    p.parent.mkdir(parents=True, exist_ok=True)
    with p.with_suffix(".partial").open("wb") as out:
        np.savez_compressed(
            out,
            keys=np.array(list(preds)),
            pred=np.concatenate(list(preds.values())),
            counts=np.array(list(map(len, preds.values())), int),
        )
    p.with_suffix(".partial").replace(p)
    p.with_suffix(".ok").write_text(digest(LOCK) + digest(p))


def original_check(key):
    from itertools import islice

    p = FOLDER / (key + "_probe.json")
    if p.exists():
        if read(p)["lock"] != digest(LOCK):
            raise ValueError("Old probe")
        return
    reader = ext.READERS["primary"]
    sample = {}
    for s in ext.SPLITS:
        original = ext.load(reader, key, s)
        for name, im in islice(reader.images(s), 3):
            sample[s, name] = (original[name], im)
    net = transfer.session(key, models.FILES[key], True)
    entry = transfer.records()[key]
    errors = []
    for old, im in sample.values():
        canvas, geom = pg.center(im)
        x = pg.blob(canvas, entry["mode"], geom)
        q = pg.decode(entry, net.run(x), geom)
        value = finish(np.column_stack((q, np.zeros(len(q), "f"))))[:, :5]
        if value.shape != old.shape or not np.isfinite(value).all():
            raise ValueError(("Different baseline membership", key))
        errors.append(abs(value - old).max(axis=0, initial=0.0))
    new = np.max(errors, axis=0)
    if new[:4].max() > 0.02 or new[-1] > 0.00002:
        raise ValueError(("Unmatched baseline", key, new))
    save(
        p,
        {"lock": digest(LOCK), "images": len(errors), "difference": new.tolist()},
        once=True,
    )


def capture(k, a):
    cfg = config()
    if cfg != read(LOCK):
        raise ValueError("Run changed")
    info = read(prepare.LOCK)["models"][k]
    if digest(models.FILES[k]) != info["source"]:
        raise ValueError("Original changed")
    FOLDER.mkdir(parents=True, exist_ok=True)
    if a == "relocated":
        original_check(k)
        gc.collect()
        net = transfer.detector(k, coreml=True)
    elif a == "average":
        with TemporaryDirectory(dir=FOLDER) as tmp:
            dest = Path(tmp) / "average.onnx"
            dest.write_bytes(
                layout.build(models.FILES[k].read_bytes(), info["mean"]["recipe"])
            )
            if digest(dest) != info["mean"]["output"]:
                raise ValueError("Different projected mean")
            raw = models.capture(k, dest, coreml=True)

        def net(im):
            return finish(models.replay(k, raw(im)))[:, :5]
    else:
        raise ValueError(a)
    for stage in STAGES:
        r = ext.READERS[stage]
        for s in ext.SPLITS:
            p = path(k, a, r, s)
            if ready(p):
                continue
            begin = perf_counter()
            table = {i: net(im) for i, im in r.images(s)}
            score.validate_predictions(table, r.ground_truth(s))
            record(p, table)
            assert all(
                np.array_equal(t, table[i]) for i, t in fetch(k, a, r, s).items()
            )
            print(
                stage, k, a, s, len(table), round(perf_counter() - begin, 2), flush=True
            )


def collect():
    if read(LOCK) != config():
        raise ValueError("Protocol drift")
    for stage in STAGES:
        r, _ = ext.state(stage)
        r.verify(check_images=True)
    for k in sorted(cal.KEYS, key=ext.ordered):
        for a in PROJECTED:
            if all(
                ready(path(k, a, r, s))
                for r in ext.READERS.values()
                for s in ext.SPLITS
            ):
                continue
            args = [
                sys.executable,
                "-B",
                "-X",
                "faulthandler",
                "-u",
                "-m",
                __spec__.name,
                "one",
                k,
                a,
            ]
            for attempt in range(2):
                run = subprocess.run(args, check=False)
                if not run.returncode:
                    break
                print("isolated retry", k, a, attempt, run.returncode, flush=True)
            run.check_returncode()


def assess(stage):
    if read(LOCK) != config():
        raise ValueError("Unexpected state")
    r, entries = ext.state(stage)
    primary = ext.READERS["primary"]
    previous = read(ext.REPORT / (stage + ".json"))
    support = fewshot.sealed()
    fam = {k: t["family"] for k, t in entries.items()}
    pairs = [
        ("relocated", "base"),
        ("relocated", "constant4"),
        ("relocated", "folded"),
        ("relocated", "canvas4"),
        ("relocated", "average"),
        ("average", "base"),
        ("folded", "average"),
    ]
    if stage == "confirm":
        for n in BUDGETS:
            pairs.extend(
                [
                    (a + str(n), "base" + str(n))
                    for a in ["relocated", "folded", "average"]
                ]
            )
            pairs.append(("folded" + str(n), "average" + str(n)))
    outputs = {}
    aggregated = []
    for j, s in enumerate(ext.SPLITS):
        gt = r.ground_truth(s)
        columns = primary.ground_truth(s)
        names = fewshot.ids(columns, s)
        w = score.st.grouped_weights(
            r.scene_ids(s), score.SEED + j + (10 if stage == "confirm" else 0)
        )
        table = {}
        sizes = r.table(s)
        for k, e in entries.items():
            p = {a: fetch(k, a, r, s) for a in DEPLOY}
            for a in ("constant4", "canvas4"):
                p[a] = {
                    i: cal.apply(e, a, t, sizes[i]["wh"]) for i, t in p["base"].items()
                }
            if stage == "confirm":
                for a in DEPLOY:
                    source = fetch(k, a, primary, s)
                    raw = [fewshot.offset(source[i], columns[i]) for i in names[:64]]
                    for n in BUDGETS:
                        d = fewshot.estimate(raw[:n])
                        step = {"delta": np.zeros(4) if d is None else d}
                        if a == "base":
                            np.testing.assert_array_equal(
                                step["delta"],
                                support[s]["models"][k]["direct" + str(n)]["delta"],
                            )
                        p[a + str(n)] = {
                            i: fewshot.apply(v, step) for i, v in p[a].items()
                        }
            table[k] = {}
            for a, v in p.items():
                table[k][a] = score.distributions(v, gt, w)
                ref = ("direct" + a[4:]) if a in ("base16", "base64") else a
                if ref in (
                    "base",
                    "folded",
                    "constant4",
                    "canvas4",
                    "direct16",
                    "direct64",
                ):
                    np.testing.assert_allclose(
                        previous["panels"][s]["models"][k][ref]["ap"],
                        table[k][a][:, 0],
                        rtol=0.0,
                        atol=1.0e-8,
                    )
            print("scored", stage, k, s, flush=True)
        all_scores = {
            a: score.st.balanced(
                {k: d[a] for k, d in table.items()}, sorted(table), fam
            )
            for a in table[k]
        }
        aggregated.append(all_scores)
        outputs[s] = {
            "averages": {a: v[:, 0].tolist() for a, v in all_scores.items()},
            "comparisons": score.summarize(all_scores, pairs),
            "models": {
                k: {a: v[:, 0].tolist() for a, v in q.items()} for k, q in table.items()
            },
        }
    macro = score.cross(aggregated)
    probes = {k: read(FOLDER / (k + "_probe.json")) for k in entries}
    save(
        prepare.REPORT / ("external_" + stage + ".json"),
        {
            "lock": digest(LOCK),
            "stage": stage,
            "scope": "Reused local external panels; pointwise intervals. Do not report this follow-up as a fresh test.",
            "probes": probes,
            "panels": outputs,
            "averages": {a: v[:, 0].tolist() for a, v in macro.items()},
            "contrasts": score.summarize(macro, pairs),
        },
        once=True,
    )


if __name__ == "__main__":
    arg = sys.argv[1]
    if arg == "seal":
        if LOCK.exists() or FOLDER.exists():
            raise ValueError("Not the first run")
        save(LOCK, config(), once=True)
    elif arg == "all":
        collect()
        for stage in STAGES:
            assess(stage)
    elif arg == "one":
        capture(sys.argv[2], sys.argv[3])
    elif arg == "score":
        assess(sys.argv[2])
    else:
        raise ValueError("Choose seal/all/one/score")
