"""Decoded cache, preserving anchor IDs through NMS and the fixed-proposal comparison."""

import json
from pathlib import Path

import numpy as np
from scipy.special import expit

from engine import nms
from experiments.budget.yolo.common import PANELS
from experiments.budget.yolo.common import ROOT as PRIOR
from experiments.budget.yolo.replay import level, predict, read
from experiments.direction.metrics import PROXIES, external_sample
from experiments.frontier.wider_ap import flags
from silicon import indexed_nms

HERE = Path(__file__).resolve().parents[3]
ROOT = HERE / "data/budget/gate"
OUT = HERE / "reports/budget/gate"
if (PRIOR / "selected.npy").is_file():
    BASE = np.load(PRIOR / "selected.npy")
else:
    BASE = np.array(json.loads((OUT / "recipe.json").read_text())["delta"], "f")
    BASE[:, :, 5::6] = 0
BASE[:, :, 4::6] = 0
assert not np.any(BASE[:, :, 5::6])
EMPTY = np.zeros((9, 19), "f")


def compose(delta):
    op = BASE.copy()
    for key in range(9):
        op[key // 3, :, 6 * (key % 3) + 5] += delta[key]
    return op


class Panel:
    def __init__(self, domain, part):
        cache, self.gt = read("pruned", domain, part)
        self.domain, self.part = domain, part
        cols = []
        groups = []
        boxes = []
        self.slices = []
        offset = 0
        for name, (scale, rows) in cache.items():
            start = offset
            for l, item in enumerate(rows):
                d, a, i = level(item, l, BASE[l])
                cols.append(item[1][i])
                groups.append(a + 3 * l)
                boxes.append(d)
                offset += len(d)
            self.slices.append((name, scale, slice(start, offset)))
        cols = np.vstack(cols)
        self.x = np.column_stack((cols, np.ones(len(cols), "f")))
        self.groups = np.concatenate(groups)
        idx = np.arange(len(cols))
        self.obj = cols[idx, self.groups % 3 * 6 + 4]
        self.cls = cols[idx, self.groups % 3 * 6 + 5]
        d = np.vstack(boxes)
        self.baseline = self.admit(d[:, 4])
        self.boxes = np.zeros((len(d), 15), "f")
        self.boxes[:, :2] = d[:, :2] - 0.5 * d[:, 2:4]
        self.boxes[:, 2:4] = d[:, 2:4]
        # The first landmark slot is unused in this graph. Carry cell identity
        # through the unmodified suppression kernel to recover training inputs.
        self.boxes[:, 4] = idx
        self.boxes[:, -1] = d[:, 4]
        np.testing.assert_array_equal(self.score(EMPTY), d[:, 4])

    def admit(self, scores):
        keep = scores > 0.05
        for _, _, s in self.slices:
            if s.stop - s.start > 5000:
                ids = np.flatnonzero(keep[s]) + s.start
                extra = np.argsort(-scores[ids], kind="stable")[5000:]
                keep[ids[extra]] = False
        return keep

    def score(self, gate):
        dc = np.einsum("ij,ij->i", self.x, gate[self.groups])
        return expit(self.obj) * expit(self.cls + dc)

    def decoded(self, scores, fixed):
        admitted = self.baseline if fixed else self.admit(scores)
        if not np.all(scores[admitted] > 0):
            raise ValueError("Degenerate probabilities")
        for k, (r, x, y), s in self.slices:
            rows = self.boxes[s][admitted[s]]
            rows[:, -1] = scores[s][admitted[s]]
            # In the counterfactual, don't let the small-set cv2 NMS wrapper
            # accidentally apply the 0.05 gate again after freezing IDs.
            if fixed and len(rows) < 48:
                keep = nms(rows, 0.0)[:750]
            else:
                keep = indexed_nms(rows, 640)[:750]
            keep[:, :2] -= (x, y)
            keep[:, :4] /= r
            yield k, keep[:, [0, 1, 2, 3, -1]].copy(), keep[:, 4].astype(int)

    def examples(self):
        if self.part != "fit":
            raise ValueError("Only fit positives and negatives may train the gate")
        ids = []
        labels = []
        for k, p, idx in self.decoded(self.score(EMPTY), False):
            gt, v = self.gt[k]
            if not len(p):
                continue
            if not len(gt):
                ids.append(idx)
                labels.append(np.zeros(len(idx)))
                continue
            valid, hit = flags(p, gt, v[:, None])
            ids.append(idx[valid[:, 0]])
            labels.append(hit[valid[:, 0], 0])
        ids = np.concatenate(ids)
        return (
            self.x[ids].astype("d"),
            self.groups[ids],
            self.obj[ids].astype("d"),
            np.concatenate(labels).astype("d"),
        )

    def evaluate(self, gate, fixed, verify=False):
        scores = self.score(gate)
        preds = {k: p for k, p, idx in self.decoded(scores, fixed)}
        if verify:
            cache, _ = read("pruned", self.domain, self.part)
            for k, (scale, rows) in cache.items():
                ref = predict(scale, rows, compose(gate))
                np.testing.assert_allclose(preds[k], ref, rtol=0, atol=1e-6)
        accepted = self.baseline if fixed else self.admit(scores)
        ap = external_sample(preds, self.gt, {k: 0 for k in self.gt}, np.ones((40, 1)))[0]
        empty = [k for k, (b, _) in self.gt.items() if not len(b)]
        return dict(zip(PROXIES, ap.tolist(), strict=True)) | {
            "images": len(preds),
            "empty": len(empty),
            "empty_fp50": sum(int((preds[k][:, 4] >= 0.5).any()) for k in empty),
            "proposals": int(accepted.sum()),
            "pre_cap": None if fixed else int((scores > 0.05).sum()),
            "added": int((accepted & ~self.baseline).sum()),
            "removed": int((~accepted & self.baseline).sum()),
            "detections": sum(map(len, preds.values())),
        }


def training():
    for domain in PANELS:
        p = Panel(domain, "fit")
        x, g, s, y = p.examples()
        np.savez(ROOT / f"{domain}_examples.npz", x=x, g=g, s=s, y=y)
        print(domain, len(y), y.mean(), np.bincount(g), flush=True)


if __name__ == "__main__":
    training()
    for d in PANELS:
        panel = Panel(d, "dev")
        real = panel.evaluate(EMPTY, False, verify=True)
        fixed = panel.evaluate(EMPTY, True)
        assert real == fixed | {"pre_cap": real["pre_cap"]}
        print(d, real, flush=True)
