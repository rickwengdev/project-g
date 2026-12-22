"""GPT-2 small, its tokenizer and plain English text, all from the local cache."""

import json
import re
import struct
from functools import lru_cache
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

HUB = Path.home() / ".cache/huggingface"
TEXT = HUB / "datasets/HuggingFaceH4___no_robots"


def snapshot():
    return next((HUB / "hub/models--openai-community--gpt2/snapshots").iterdir())


def tensors(path):
    with open(path, "rb") as f:
        n = struct.unpack("<Q", f.read(8))[0]
        head = json.loads(f.read(n))
    raw = np.memmap(path, mode="r", offset=8 + n, dtype=np.uint8)
    out = {}
    for k, v in head.items():
        if k == "__metadata__":
            continue
        a, b = v["data_offsets"]
        assert v["dtype"] == "F32", (k, v["dtype"])
        out[k] = torch.from_numpy(np.frombuffer(raw[a:b].tobytes(), "<f4").reshape(v["shape"]).copy())
    return out


class Block(nn.Module):
    """Weights keep the published (input, output) orientation of Conv1D."""

    def __init__(self, t, i):
        super().__init__()
        p = f"h.{i}."
        for name in ("ln_1", "ln_2"):
            layer = nn.LayerNorm(768, eps=1e-5)
            layer.weight.data, layer.bias.data = t[p + name + ".weight"], t[p + name + ".bias"]
            setattr(self, name, layer)
        for name in ("attn.c_attn", "attn.c_proj", "mlp.c_fc", "mlp.c_proj"):
            key = name.replace(".", "_")
            self.register_parameter(key + "_w", nn.Parameter(t[p + name + ".weight"]))
            self.register_parameter(key + "_b", nn.Parameter(t[p + name + ".bias"]))

    def attention(self, x):
        b, n, d = x.shape
        q, k, v = (x @ self.attn_c_attn_w + self.attn_c_attn_b).split(d, 2)
        q, k, v = (z.view(b, n, 12, d // 12).transpose(1, 2) for z in (q, k, v))
        y = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        return y.transpose(1, 2).reshape(b, n, d) @ self.attn_c_proj_w + self.attn_c_proj_b

    def hidden(self, x):
        """Post-activation MLP features for a normalised residual input."""
        return F.gelu(x @ self.mlp_c_fc_w + self.mlp_c_fc_b, approximate="tanh")

    def mlp(self, x):
        return self.hidden(x) @ self.mlp_c_proj_w + self.mlp_c_proj_b

    def forward(self, x):
        x = x + self.attention(self.ln_1(x))
        return x + self.mlp(self.ln_2(x))


class GPT2(nn.Module):
    def __init__(self):
        super().__init__()
        t = tensors(snapshot() / "model.safetensors")
        self.wte, self.wpe = nn.Parameter(t["wte.weight"]), nn.Parameter(t["wpe.weight"])
        self.h = nn.ModuleList(Block(t, i) for i in range(12))
        self.ln_f = nn.LayerNorm(768, eps=1e-5)
        self.ln_f.weight.data, self.ln_f.bias.data = t["ln_f.weight"], t["ln_f.bias"]

    def forward(self, ids):
        x = self.wte[ids] + self.wpe[: ids.shape[1]]
        for b in self.h:
            x = b(x)
        return self.ln_f(x) @ self.wte.T


def load():
    return GPT2().eval().requires_grad_(False)


class Tokenizer:
    PATTERN = re.compile(r"'s|'t|'re|'ve|'m|'ll|'d| ?[^\W\d_]+| ?\d+| ?(?:[^\s\w]|_)+|\s+(?!\S)|\s+")

    def __init__(self):
        keep = [*range(33, 127), *range(161, 173), *range(174, 256)]
        table, n = {b: chr(b) for b in keep}, 0
        for b in range(256):
            if b not in table:
                table[b] = chr(256 + n)
                n += 1
        self.byte, self.back = table, {v: k for k, v in table.items()}
        self.ids = json.loads((snapshot() / "vocab.json").read_text())
        self.words = {v: k for k, v in self.ids.items()}
        lines = (snapshot() / "merges.txt").read_text().split("\n")[1:]
        self.rank = {tuple(x.split()): i for i, x in enumerate(lines) if len(x.split()) == 2}
        self.piece = lru_cache(200000)(self._piece)

    def _piece(self, word):
        parts = list(word)
        while len(parts) > 1:
            pairs = [(self.rank.get(p, 1 << 30), i) for i, p in enumerate(zip(parts, parts[1:]))]
            r, i = min(pairs)
            if r == 1 << 30:
                break
            parts[i : i + 2] = [parts[i] + parts[i + 1]]
        return [self.ids[p] for p in parts]

    def encode(self, text):
        return [
            i
            for w in self.PATTERN.findall(text)
            for i in self.piece("".join(self.byte[b] for b in w.encode()))
        ]

    def decode(self, ids):
        return bytes(self.back[c] for i in ids for c in self.words[int(i)]).decode("utf8", "replace")


def paragraphs(split="train"):
    """Readable English passages pulled out of the Arrow string buffers, fixed order."""
    path = next(TEXT.rglob(f"no_robots-{split}.arrow"))
    raw = path.read_bytes().decode("utf8", "ignore")
    runs = re.findall(r"[\t\n\x20-\x7e\u2010-\u2027]{400,}", raw)
    seen, out = set(), []
    for r in runs:
        for part in re.split(r"\n\s*\n", r):
            p = part.strip()
            if len(p) >= 300 and p.count(" ") > 40 and p not in seen:
                seen.add(p)
                out.append(p)
    return out


def token_blocks(split, count, length=128):
    """count x length ids, one block per distinct passage, passages shorter than that are skipped."""
    tok, rows = Tokenizer(), []
    for p in paragraphs(split):
        ids = tok.encode(p)
        if len(ids) >= length:
            rows.append(ids[:length])
        if len(rows) == count:
            break
    return torch.tensor(rows)
