"""Train the small series backbones and keep only what the readout cut needs.

usage: nets {dev|confirm} index count
"""

from . import threads

import sys
import time

import numpy as np
import torch

from experiments.operator_routes.common import series
from experiments.universal_delta import bench

from . import files, freeze

CACHE = series.ROOT / "data/operator_routes/prior_damping/nets"
KINDS, SEEDS = ("conv", "attention"), (137, 281, 523)
GROUPS = {"dev": series.DEV, "confirm": series.CONFIRM}


def path(task, kind, seed):
    return CACHE / f"{task}_{kind}_{seed}.npz"


def readout_inputs(net, x):
    kept = []
    hook = net.readout.register_forward_pre_hook(lambda m, a: kept.append(a[0]))
    with torch.inference_mode():
        out = torch.cat([net(b) for b in x.split(256)])
    hook.remove()
    return torch.cat(kept).numpy(), out.numpy()


def build(task, kind, seed):
    x, y, xt, yt = series.load(task)
    x, y, xt = torch.from_numpy(x).float(), torch.from_numpy(y), torch.from_numpy(xt).float()
    net = bench.train(task, seed, kind, x, y)
    train, _ = readout_inputs(net, x)
    test, logits = readout_inputs(net, xt)
    a, b = net.readout[0], net.readout[2]
    f = lambda t: t.detach().numpy()  # noqa: E731
    files.save_arrays(path(task, kind, seed), train=train, test=test, logits=logits, yt=yt,
                     W1=f(a.weight).T, b1=f(a.bias), W2=f(b.weight).T, b2=f(b.bias))


def main(group, index, count):
    freeze.require(group)
    torch.set_num_threads(threads.COUNT)
    jobs = [(t, k, s) for t in GROUPS[group] for k in KINDS for s in SEEDS]
    for job in jobs[index::count]:
        if not path(*job).exists():
            tick = time.perf_counter()
            build(*job)
            print(*job, round(time.perf_counter() - tick, 1), flush=True)


if __name__ == "__main__":
    main(sys.argv[1], int(sys.argv[2]), int(sys.argv[3]))
