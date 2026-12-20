"""Supplement the five previously inspected tasks. Do not mix them into the 15-task test."""
from functools import partial
import json
import sys
import torch
from experiments.cvrm.train import run,SEEDS as INITIAL,MODES as OLD,TASKS
from experiments.cvrm.data import CACHE as BASE
from .model import classifier
from .data import CACHE,SEEDS

DEST=CACHE/'legacy'


def collect(seed):
    DEST.mkdir(parents=True,exist_ok=True)
    for task in ('ford',*TASKS):
        for mode in ('anchored','linear',*OLD):
            file=f'{task}_{seed}_{mode}.json'
            if mode in OLD and seed in INITIAL and (BASE/file).exists():
                r=json.loads((BASE/file).read_text())
                if (r['task'],r['kind'],r['seed'])!=(task,mode,seed):
                    raise ValueError('Invalid archived run')
                continue
            if (DEST/file).exists():
                continue
            run(task,mode,seed,factory=partial(classifier,width=24),destination=DEST)


if __name__=='__main__':
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    for v in sys.argv[1:]:
        if int(v) not in SEEDS:
            raise ValueError('Use a paired seed')
        collect(int(v))
