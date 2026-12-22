"""Boundary case: the MLP of one GPT-2 small block, 3072 to 1024 units, repaired from few tokens.

usage: tokens {blocks|dev|confirm}
A calibration input is a token; folds split passages. The cut layer acts at every position, and the
KL is that of the next-token distribution at every calibration position or every fourth test position.
"""

from . import threads

import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
from sklearn.covariance import ledoit_wolf

from experiments.operator_routes.common import gpt2, images

from . import core, files, freeze

OUT = images.ROOT / "data/operator_routes/prior_damping/tokens"
BLOCKS = Path(__file__).with_name("blocks.json")
LENGTH, KEEP = 64, 1024
LAYERS, PASSAGES = (2, 5, 8), (4, 16)
DRAWS = {"dev": 1, "confirm": 3}
READ = torch.arange(3, LENGTH - 1, 4)


class MLP:
    has_positions = has_views = has_pushed = False

    def __init__(self, net, index, pool, test):
        self.net, self.index, self.block, self.keep_count = net, index, net.h[index], KEEP
        f64 = lambda t: t.detach().double().numpy()  # noqa: E731
        b = self.block
        self.W1, self.b1 = f64(b.mlp_c_fc_w), f64(b.mlp_c_fc_b)
        self.W, self.b = f64(b.mlp_c_proj_w), f64(b.mlp_c_proj_b)
        self.linear = self.W1.T @ self.W1
        self.pool, self.test = pool, test

    @torch.inference_mode()
    def before(self, ids):
        """Residual stream after the attention of this block, and the normalised MLP input."""
        x = self.net.wte[ids] + self.net.wpe[: ids.shape[1]]
        for b in self.net.h[: self.index]:
            x = b(x)
        x = x + self.block.attention(self.block.ln_1(x))
        return x, self.block.ln_2(x)

    @torch.inference_mode()
    def after(self, x, positions):
        for b in self.net.h[self.index + 1 :]:
            x = b(x)
        return self.net.ln_f(x)[:, positions] @ self.net.wte.T

    def load(self, passages):
        """Rows are tokens, numbered passage by passage."""
        self.stream, u = self.before(self.pool[passages])
        self.H = self.block.hidden(u).flatten(0, 1).double().numpy()
        self.U = u.flatten(0, 1).double().numpy()
        self.every = torch.arange(LENGTH)
        self.ref = self.after(self.stream + self.block.mlp(u), self.every).log_softmax(-1)
        return np.arange(len(self.H)), np.repeat(np.arange(len(passages)), LENGTH)

    def features(self, rows):
        return self.H[rows]

    def kl(self, Y, rows):
        """rows are whole passages, in order."""
        part = rows[::LENGTH] // LENGTH
        assert np.array_equal(rows, (part[:, None] * LENGTH + np.arange(LENGTH)).ravel())
        y = torch.from_numpy(Y.astype("f")).view(len(part), LENGTH, -1)
        q = self.after(self.stream[part] + y, self.every).log_softmax(-1)
        p = self.ref[part]
        return (p.exp() * (p - q)).sum(-1).flatten().double().numpy()

    def calibrate(self, rows):
        m, S = core.covariance(self.H[rows])
        U = self.U[rows]
        a, V = U.mean(0) @ self.W1 + self.b1, self.W1.T @ ledoit_wolf(U)[0] @ self.W1
        T, first = (core.hermite(a, V, "gelu", k) for k in (core.ORDER, 1))
        return core.Calibration(m, S, targets=core.common_targets(S, None, T, first, self.linear))

    @torch.inference_mode()
    def score(self, keep, fits, batch=16):
        """(arms, 4, test passages, read positions)."""
        out = np.full((len(core.ARMS), 4, len(self.test), len(READ)), np.nan, "f")
        kept = torch.from_numpy(keep)
        for i in range(0, len(self.test), batch):
            x, u = self.before(self.test[i : i + batch])
            h = self.block.hidden(u)
            ref = self.after(x + self.block.mlp(u), READ).flatten(0, 1).numpy()
            for arm, (w, b, _, _) in fits.items():
                y = h[..., kept] @ torch.from_numpy(w.astype("f")) + torch.from_numpy(b.astype("f"))
                got = self.after(x + y, READ).flatten(0, 1).numpy()
                out[core.ARMS.index(arm), :, i : i + batch] = core.compare(ref, got).reshape(4, len(x), -1)
        return out


def grams(rows, n=8):
    return {tuple(r[i : i + n]) for r in rows for i in range(len(r) - n + 1)}


def write_blocks(probe):
    """Confirmation passages share no 8-token run with development, probe passages or each other."""
    train, test = (gpt2.token_blocks(s, 10**6, LENGTH).tolist() for s in ("train", "test"))
    seen = grams(train[:64]) | grams(probe)

    def pick(rows, start, count):
        found = []
        for i in range(start, len(rows)):
            if len(found) < count and not grams([rows[i]]) & seen:
                seen.update(grams([rows[i]]))
                found.append(i)
        return found

    picked = {"dev": [list(range(32)), list(range(32, 64))]}
    picked["confirm"] = [pick(train, 64, 256), pick(test, 0, 128)]
    files.save_json(BLOCKS, picked)
    print({k: [len(v) for v in w] for k, w in picked.items()})


def main(group):
    freeze.require(group)
    torch.set_num_threads(threads.COUNT)
    chosen = json.loads(BLOCKS.read_text())[group]
    splits = ("train", "train" if group == "dev" else "test")
    pool, test = (gpt2.token_blocks(s, max(c) + 1, LENGTH)[c] for s, c in zip(splits, chosen))
    net = gpt2.load()
    for index in LAYERS:
        layer = MLP(net, index, pool, test)
        for count in PASSAGES:
            for draw in range(DRAWS[group]):
                file = OUT / f"{group}_{index}_{count * LENGTH}_{draw}.npz"
                if file.exists():
                    continue
                tick = time.perf_counter()
                passages = np.random.default_rng([count, draw]).permutation(len(pool))[:count]
                keep, fits = core.repair_all(layer, *layer.load(passages))
                knobs = np.full((len(core.ARMS), 2), np.nan)
                for arm, (_, _, a, lam) in fits.items():
                    knobs[core.ARMS.index(arm)] = a, lam
                files.save_arrays(file, metrics=layer.score(keep, fits), knobs=knobs, keep=keep, passages=passages)
                print(group, index, count * LENGTH, draw, round(time.perf_counter() - tick, 1), flush=True)


if __name__ == "__main__":
    if sys.argv[1] == "blocks":
        write_blocks(np.load(sys.argv[2]).tolist())
    else:
        main(sys.argv[1])
