"""Exploratory late fusion. Freeze the global coefficient on non-test identities only."""

import itertools
import json
from time import perf_counter

import numpy as np

from curate import BINS
from dataset import SEED, decode, images, partitions
from engine import DATA, MODELS, primary
from evaluate import age_quality, bootstrap
from silicon import CloseDetector, SiliconHeads
from train_silicon import load_cache

from .assets import LOCAL, OUT
from .external import FaceAge
from .face_cache import atomic_save, crop_face


def calibration_ix(ids):
    # Equal cap per subject to prevent weighting prolific subjects more heavily.
    rng = np.random.default_rng(SEED + 31)
    subsets = []
    for ix in partitions(ids)[1:3]:
        groups = [rng.permutation(ix[ids[ix] == p])[:6] for p in np.unique(ids[ix])]
        subsets.append(np.concatenate(groups))
    return subsets


def collect():
    with np.load(DATA / "portraits.npz") as f:
        ids = f["ids"]
    chosen = np.concatenate(calibration_ix(ids))
    ix = {i: j for j, i in enumerate(chosen)}
    preds = np.full(len(chosen), np.nan)
    model = FaceAge(True)
    d = CloseDetector()
    start = perf_counter()
    for i, (_, _, raw) in enumerate(images()):
        if i not in ix:
            continue
        im = decode(raw)
        row = primary(d(im), im.shape)
        if row is not None:
            preds[ix[i]] = model(crop_face(im, row))
    atomic_save("age_aux.npz", ix=chosen, pred=preds)
    print("aux", len(preds), int(np.isfinite(preds).sum()), round(perf_counter() - start, 1), flush=True)


def select(native, external, ages):
    candidates = []
    for weight in np.linspace(0, 1, 21):
        residuals = ages - (1 - weight) * native - weight * external
        bias = float(np.median(residuals))
        candidates.append((float(np.mean(np.abs(residuals - bias))), float(weight), bias))
    return min(candidates)


def combine(native, external, w, bias):
    return np.clip(native * (1 - w) + external * w + bias, 0, 110)


def fit():
    ids, y, v, z, valid = load_cache()
    tune, cal = calibration_ix(ids)
    with np.load(LOCAL / "age_aux.npz") as f:
        if not np.array_equal(f["ix"], np.r_[tune, cal]):
            raise ValueError("Wrong age split")
        other = np.full(len(ids), np.nan)
        other[f["ix"]] = f["pred"]
    tune, cal = [ix[valid[ix] & np.isfinite(other[ix])] for ix in (tune, cal)]
    native = SiliconHeads().estimate(v, z)
    loss, w, bias = select(native[tune], other[tune], y[tune])
    pred = combine(native[cal], other[cal], w, bias)
    radius = float(np.sort(abs(pred - y[cal]))[int(np.ceil(0.9 * (len(cal) + 1))) - 1])
    np.savez(MODELS / "age_fusion.npz", w=w, bias=bias, radius=radius, version=SiliconHeads().version)
    info = {"tune_n": len(tune), "cal_n": len(cal), "loss": loss, "w": w, "bias": bias, "radius": radius}
    (OUT / "age_fusion_fit.json").write_text(json.dumps(info, indent=2) + "\n")
    print(info, flush=True)


def evaluate():
    ids, y, v, z, valid = load_cache()
    with np.load(MODELS / "age_fusion.npz") as params, np.load(LOCAL / "age_mivolo.npz") as f:
        ix = partitions(ids)[-1]
        if not np.array_equal(ix, f["ix"]):
            raise ValueError("Test order")
        native = SiliconHeads().estimate(v[ix], z[ix])
        other = f["age"]
        assert valid[ix].all() and np.isfinite(other).all()
        pred = combine(native, other, params["w"], params["bias"])
        truth = y[ix]
        result = age_quality(truth, pred, float(params["radius"]))
        result["groups"] = {}
        for lo, hi in itertools.pairwise(BINS):
            use = (truth >= lo) & (truth < hi)
            result["groups"][str(lo)] = age_quality(truth[use], pred[use])
        for name, ref in [("native", native), ("mivolo", other)]:
            result["minus_" + name] = bootstrap((abs(pred - truth) - abs(ref - truth))[:, None], ids[ix])
    (OUT / "age_fusion.json").write_text(json.dumps(result, indent=2) + "\n")
    print(result["mae"], result["minus_native"], result["minus_mivolo"])


if __name__ == "__main__":
    import sys

    if "--cached" not in sys.argv:
        collect()
    fit()
    evaluate()


class AgeFusion:
    def __init__(self, head, coreml):
        with np.load(MODELS / "age_fusion.npz", allow_pickle=False) as params:
            if str(params["version"]) != head.native_version:
                raise ValueError("Age calibration does not match native head")
            self.weight = float(params["w"])
            self.bias = float(params["bias"])
            self.radius = float(params["radius"])
        self.model = FaceAge(coreml)

    def __call__(self, img, face, native):
        crop = crop_face(img, face)
        if not crop.size:
            raise ValueError("Empty face crop")
        return float(combine(native, self.model(crop), self.weight, self.bias))
