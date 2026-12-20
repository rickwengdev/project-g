"""Additional exploratory, non-CUDA Mamba block using mambapy, not a full Mamba model."""

import sys

import torch

from .data import SEEDS, TASKS
from .study import trial

if __name__ == "__main__":
    shard = int(sys.argv[1])
    if shard not in range(3):
        raise ValueError(shard)
    torch.set_num_interop_threads(1)
    torch.set_num_threads(1)
    for name in TASKS[shard::3]:
        for seed in SEEDS:
            result = trial(name, seed, "mamba", 24)
            print(name, seed, result["train_s"], flush=True)
