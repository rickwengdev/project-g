"""Freeze the development choices, then turn the confirmation cells into the plan's statistics.

python -B -m experiments.operator_routes.noise_metric.analyse {freeze|confirm}
"""

from .settings import CACHE, FULL, PENALTIES, REPORT, SEED, SHOTS  # sets the thread limits first

import hashlib
import json
import sys
from datetime import datetime
from pathlib import Path

import numpy as np

from experiments.operator_routes.common import series

from . import run

RESAMPLES = 20_000
SETTINGS = (*SHOTS, FULL)
LOO = len(PENALTIES)  # column of the leave-one-out result in the stored accuracies
LABELS = {
    "B1": "fixed map, no whitening", "B2": "noise metric (proposal)", "B3": "diagonal of the noise metric",
    "B4": "white-noise covariance", "B5": "random-walk covariance", "B6": "permuted feature indices",
    "B7": "adjacent-threshold differences", "B8": "MiniRocket fitted on support",
    "B9": "MiniRocket fitted on training pool", "B10": "original ROCKET", "B11": "U(-1,1) thresholds",
    "B12": "covariance of the 35 development tasks", "B13": "Ledoit-Wolf, support within class",
    "B14": "Ledoit-Wolf, training pool", "B15": "1-NN Euclidean", "B16": "1-NN DTW 10%", "B17": "RBF kernel ridge",
}


def read(mode, names):
    out = {}
    for name in names:
        with np.load(CACHE / mode / f"{name}.npz") as z:
            out[name] = dict(z)
    return out


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def development():
    """Per arm: the option with the best few-shot mean when every shot count has its own best penalty."""
    cells = read("dev", series.DEV)
    first = cells[series.DEV[0]]
    # mean[variant, setting, penalty]: tasks weighted equally, draws averaged inside a task
    mean = np.stack([np.stack([c["acc"][:, c["shot"] == s].mean(1) for s in SETTINGS], 1)
                     for c in cells.values()]).mean(0)
    table, options, penalties = {}, {}, {}
    for i, variant in enumerate(first["variants"]):
        arm, option = str(variant).split("|")
        best = mean[i, :, :LOO].argmax(1)
        value = mean[i, np.arange(len(SETTINGS)), best]
        row = dict(few=float(value[:-1].mean()), per_setting=value.round(3).tolist(),
                   penalties=[PENALTIES[k] for k in best], loo=mean[i, :, LOO].round(3).tolist())
        table.setdefault(arm, {})[option] = row
    for arm, rows in table.items():
        option = max(rows, key=lambda k: rows[k]["few"])
        options[arm] = next(o for o in run.OPTIONS[arm] if str(o) == option)
        penalties[arm] = rows[option]["penalties"]
    return options, penalties, table


def freeze():
    path = REPORT / "freeze.json"
    assert not path.exists() and not (CACHE / "confirm").exists()
    here = Path(__file__).parent
    plan = digest(here / "PLAN.md")
    assert plan == (REPORT / "plan.sha256").read_text().split()[0]
    options, penalties, table = development()
    scripts = {p.name: digest(p) for p in sorted(here.glob("*.py"))}
    scripts["../common/series.py"] = digest(here.parent / "common/series.py")
    constants = {n: digest(CACHE / n) for n in ("constants.npz", "real_all.npz", "rocket_noise.npz")}
    frozen = dict(time=datetime.now().astimezone().isoformat(), plan=plan, scripts=scripts, constants=constants,
                  settings=list(SETTINGS), full_split_code=FULL, options=options, penalties=penalties,
                  selection_rule="option with the best development mean over 1, 3, 5, 10 shots, each shot count "
                                 "with its own best penalty; the full split uses the same option and its own penalty",
                  development=table, stage1=list(run.STAGE1), stage2=list(run.STAGE2),
                  resamples=RESAMPLES, seed=SEED)
    path.write_text(json.dumps(frozen, indent=1))
    show = lambda row: f"{row['few']:.3f} {row['per_setting']} {row['penalties']}"
    for arm, rows in table.items():
        for option, row in rows.items():
            print(arm, option, "*" if str(options[arm]) == option else " ", show(row), "loo", row["loo"])


def rows_of(cells, frozen):
    """Long table of the confirmation: frozen-penalty and leave-one-out accuracy for every cell."""
    columns = {k: [] for k in ("task", "arm", "shot", "draw", "accuracy", "accuracy_loo")}

    def extend(task, arm, c, accuracy, loo):
        for key, value in (("task", [task] * len(accuracy)), ("arm", [arm] * len(accuracy)), ("shot", c["shot"]),
                           ("draw", c["draw"]), ("accuracy", accuracy), ("accuracy_loo", loo)):
            columns[key].extend(value)

    for task, c in cells.items():
        for i, variant in enumerate(c["variants"]):
            arm = str(variant).split("|")[0]
            at = np.array([PENALTIES.index(frozen["penalties"][arm][SETTINGS.index(s)]) for s in c["shot"]])
            extend(task, arm, c, c["acc"][i, np.arange(len(at)), at], c["acc"][i, :, LOO])
        for arm, accuracy in zip(run.DIRECT, c["direct"]):
            if np.isfinite(accuracy).all():
                extend(task, arm, c, accuracy, accuracy)
    return {k: np.array(v, "f4" if k.startswith("acc") else None) for k, v in columns.items()}


def task_means(rows, tasks, column):
    """arm -> (tasks, settings) mean accuracy over draws."""
    out = {}
    for arm in LABELS:
        mine = rows["arm"] == arm
        if set(tasks) <= set(rows["task"][mine]):
            out[arm] = np.array([[rows[column][mine & (rows["task"] == t) & (rows["shot"] == s)].astype("f8").mean()
                                  for s in SETTINGS] for t in tasks])
    return out


def interval(difference):
    """Mean and 95 percent percentile interval from task resamples, with wins and losses."""
    d = np.asarray(difference)
    pick = np.random.default_rng(SEED).integers(0, len(d), (RESAMPLES, len(d)))
    low, high = np.percentile(d[pick].mean(1), (2.5, 97.5))
    return dict(mean=float(d.mean()), low=float(low), high=float(high),
                wins=int((d > 1e-9).sum()), losses=int((d < -1e-9).sum()), tasks=len(d))


def contrasts(means, base="B2"):
    """base minus every other arm, for the few-shot average and every setting."""
    out = {}
    for arm in means:
        if arm != base:
            d = means[base] - means[arm]
            out[arm] = {"few": interval(d[:, :-1].mean(1)),
                        **{f"k{s}" if s else "full": interval(d[:, i]) for i, s in enumerate(SETTINGS)}}
    return out


def decide(stage1, stage2):
    """The plan's rules, applied literally to the frozen-penalty contrasts."""
    main, bins, support = (stage1[a]["few"] for a in ("B1", "B7", "B8"))
    success = main["mean"] >= 0.5 and main["low"] > 0
    stop = {"interval_includes_zero": main["low"] <= 0 <= main["high"], "gain_over_B7_below_0.1": bins["mean"] < 0.1}
    practical = support["mean"] >= 0.5 and support["low"] > 0
    return dict(success=success, stop_reasons=stop, stop=any(stop.values()), practical=practical,
                real_but_not_useful=success and not practical,
                full_split_prediction_holds=abs(stage1["B1"]["full"]["mean"]) <= 0.5,
                stage2_gain_at_least_0_3=stage2["B1"]["few"]["mean"] >= 0.3)


def confirm():
    frozen = json.loads((REPORT / "freeze.json").read_text())
    here = Path(__file__).parent
    changed = [n for n, h in frozen["scripts"].items() if digest(here / n) != h]
    cells = read("confirm", (*frozen["stage1"], *frozen["stage2"]))
    rows = rows_of(cells, frozen)
    np.savez_compressed(REPORT / "cells.npz", **rows)
    result = dict(time=datetime.now().astimezone().isoformat(), scripts_changed_since_freeze=changed,
                  options=frozen["options"], penalties=frozen["penalties"],
                  seconds=float(sum(c["seconds"] for c in cells.values())))
    for column, tag in (("accuracy", ""), ("accuracy_loo", "_loo")):
        parts = []
        for stage in ("stage1", "stage2"):
            means = task_means(rows, frozen[stage], column)
            parts.append(contrasts(means))
            result[stage + tag] = dict(
                accuracy={a: dict(few=float(m[:, :-1].mean()), per_setting=m.mean(0).tolist()) for a, m in means.items()},
                b2_minus=parts[-1])
            if stage == "stage1":
                result["b1_minus_b8" + tag] = contrasts(means, "B1")["B8"]
                result["b12_minus_b1" + tag] = contrasts(means, "B12")["B1"]
            if not tag:
                result[stage]["per_task_few_b2_minus_b1"] = dict(
                    zip(frozen[stage], (means["B2"] - means["B1"])[:, :-1].mean(1).tolist()))
        result["decision" + tag] = decide(*parts)
    (REPORT / "result.json").write_text(json.dumps(result, indent=1))
    for stage in ("stage1", "stage2", "stage1_loo", "stage2_loo"):
        print(f"\n{stage}\n| arm | few | 1 | 3 | 5 | 10 | full | B2 minus arm, few | B2 minus arm, full |\n" + "|---" * 9 + "|")
        for arm, a in result[stage]["accuracy"].items():
            difference = result[stage]["b2_minus"].get(arm)
            text = [f"{d['mean']:+.3f} [{d['low']:+.3f}, {d['high']:+.3f}] {d['wins']}/{d['losses']}"
                    for d in ((difference["few"], difference["full"]) if difference else ())] or ["", ""]
            print(f"| {arm} {LABELS[arm]} |", " | ".join(f"{v:.2f}" for v in (a["few"], *a["per_setting"])),
                  "|", " | ".join(text), "|")
    print(json.dumps({k: v for k, v in result.items() if k.startswith(("decision", "b1", "b12", "scripts", "seconds"))}, indent=1))


if __name__ == "__main__":
    {"freeze": freeze, "confirm": confirm}[sys.argv[1]]()
