"""Reconcile the archived and additional seeds. Check every individual error vector."""

import json

import numpy as np

from .data import CACHE, OUT, ROOT, SEEDS

MODES = ("anchored", "equal", "cross", "conv", "attention", "linear", "self", "none")
TASKS = ("digits", "speech", "activity", "age", "ford")
OLD = ROOT / "data/cross"


def summarize(task, key):
    scores = []
    for seed in SEEDS:
        name = f"{task}_{seed}_{key}"
        folder = (
            OLD if seed in (137, 281, 523) and key not in ("anchored", "linear") else CACHE / "legacy"
        )
        rec = json.loads((folder / (name + ".json")).read_text())
        if (rec["kind"], rec["task"], rec["seed"]) != (key, task, seed):
            raise ValueError("Incorrect run identifier")
        observations = np.load(folder / (name + ".npy"))
        if rec["test"] != len(observations) or not np.isclose(rec["value"], observations.mean()):
            raise ValueError("Summary inconsistent with sample counts")
        scores.append(rec["value"])
    return {"seeds": scores, "mean": float(np.mean(scores)), "sd": float(np.std(scores, ddof=1))}


def main():
    results = {task: {mode: summarize(task, mode) for mode in MODES} for task in TASKS}
    for task, stats in results.items():
        print(task, [round(x["mean"], 4) for x in stats.values()])
    (OUT / "legacy.json").write_text(
        json.dumps({"seed_order": SEEDS, "results": results}, indent=2) + "\n"
    )


if __name__ == "__main__":
    main()
