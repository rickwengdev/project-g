"""Supplement the five previously inspected tasks. Do not mix them into the 15-task test."""

import json
import sys
from functools import partial

import torch

from experiments.cvrm.data import CACHE as BASE
from experiments.cvrm.train import MODES as OLD
from experiments.cvrm.train import SEEDS as INITIAL
from experiments.cvrm.train import TASKS, run

from .data import CACHE, SEEDS
from .model import classifier

DEST = CACHE / "legacy"


def collect(seed):
    DEST.mkdir(parents=True, exist_ok=True)
    for task in ("ford", *TASKS):
        for mode in ("anchored", "linear", *OLD):
            file = f"{task}_{seed}_{mode}.json"
            if mode in OLD and seed in INITIAL and (BASE / file).exists():
                r = json.loads((BASE / file).read_text())
                if (r["task"], r["kind"], r["seed"]) != (task, mode, seed):
                    raise ValueError("Invalid archived run")
                continue
            if (DEST / file).exists():
                continue
            run(task, mode, seed, factory=partial(classifier, width=24), destination=DEST)


if __name__ == "__main__":
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    for v in sys.argv[1:]:
        if int(v) not in SEEDS:
            raise ValueError("Use a paired seed")
        collect(int(v))
