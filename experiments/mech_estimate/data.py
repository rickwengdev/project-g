"""Text blocks and push vectors of the feasibility check. Development text was used on 2026-12-22; confirmation text never was."""

import json
import re
from functools import lru_cache
from pathlib import Path

import numpy as np
import torch

from experiments.operator_routes.common import gpt2
from experiments.operator_routes.steering_forecast import forecast as fc

HERE = Path(__file__).parent
ROOT = HERE.parents[1]
CACHE = ROOT / "data/mech_estimate"
REPORT = ROOT / "reports/mech_estimate"
PROBES = CACHE / "probe_archive"
USED = {"train": 1000, "test": 200}  # every block below these numbers counts as used
# The probe files hold the whole text in shuffled 64-token rows. Scripts read train rows 0-255, 200-264, 1000-5095
# and 5000-5063, and test rows 0-63; the bounds below cover all of them.
PROBE_ROWS = {"train_64.npy": 5200, "test_64.npy": 256}
POOL = {"train": 9000, "test": 700}
WANT = 128
LAYERS, DOSES, MAIN = (3, 6, 9), (0.3, 0.6, 1.0), 0.6
KINDS = ("isotropic", "difference", "unembedding", "contrast")
PER_KIND = 50
SEED = {"dev": 31, "confirm": 47}


@lru_cache(None)
def blocks(split, count):
    return gpt2.token_blocks(split, count, fc.LENGTH)


def runs(text, n=8):
    words = re.findall(r"\w+", text.lower())
    return {" ".join(words[i : i + n]) for i in range(len(words) - n + 1)}


def choose():
    """Confirmation blocks that share no 8-word run with any sequence used before, written once."""
    path = HERE / "blocks.json"
    if path.exists():
        return json.loads(path.read_text())
    tok = gpt2.Tokenizer()
    seen = set()
    for split, stop in USED.items():
        for row in blocks(split, stop):
            seen |= runs(tok.decode(row.tolist()))
    for name, read in PROBE_ROWS.items():
        for row in np.load(PROBES / name)[:read]:
            seen |= runs(tok.decode(row.tolist()))
    out = {"about": "block numbers in common.gpt2.token_blocks(split, ..., 64); no 8-word run in common with train blocks < 1000, test blocks < 200 or the probe rows that any probe script could have read, nor with each other", "skipped": {}}
    for part, split in (("confirm_population", "train"), ("confirm_test", "test")):
        pool = blocks(split, POOL[split])
        rows, skipped = [], []
        for i in range(USED[split], len(pool)):
            own = runs(tok.decode(pool[i].tolist()))
            if own & seen:
                skipped.append(i)
                continue
            seen |= own
            rows.append(i)
            if len(rows) == WANT:
                break
        assert len(rows) == WANT, (part, len(rows))
        out[part] = [split, rows]
        out["skipped"][part] = len(skipped)
    out["dev_population"] = ["train", list(range(0, 128))]
    out["dev_test"] = ["train", list(range(128, 256))]
    path.write_text(json.dumps(out) + "\n")
    return out


def tokens(part):
    split, rows = choose()[part]
    return blocks(split, max(rows) + 1)[rows]


def pushes(net, phase, layer):
    """200 centred unit-length directions, 50 of each kind in a fixed order, and the residual norm that defines dose 1."""
    ids = tokens(f"{phase}_population")
    states = fc.entry(net, ids, layer)[:, 1:].flatten(0, 1)
    unit = float(fc.center(states).norm(dim=-1).median())
    rng = np.random.default_rng(SEED[phase] + layer)
    table = fc.center(net.wte.cpu() - net.wte.cpu().mean(0))
    current = ids[:, 1:].flatten()
    common = torch.bincount(current, minlength=len(table)).argsort(descending=True)[: 2 * PER_KIND]
    mean = torch.stack([states[current == t].mean(0) for t in common])
    rows = {
        "isotropic": torch.tensor(rng.standard_normal((PER_KIND, fc.WIDTH)), dtype=torch.float32),
        "difference": torch.stack([states[a] - states[b] for a, b in (rng.choice(len(states), 2, replace=False) for _ in range(PER_KIND))]),
        "unembedding": table[rng.integers(20000, size=PER_KIND)],
        "contrast": mean[0::2] - mean[1::2],
    }
    out = torch.cat([rows[k] for k in KINDS])
    out = fc.center(out)
    return out / out.norm(dim=-1, keepdim=True), unit


def kind_of(index):
    return KINDS[index // PER_KIND]


def subset(per_kind):
    """Indices of the first `per_kind` directions of each kind."""
    return [k * PER_KIND + i for k in range(len(KINDS)) for i in range(per_kind)]
