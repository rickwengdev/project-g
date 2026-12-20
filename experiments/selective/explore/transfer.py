"""Reference-calibrated absolute drift versus purely relative agreement.

This is an exploratory *supervised source* experiment. The first 160 WIDER
training frames supply a coordinate convention for reference detectors.
No target-family detector participates in estimating its own transferred
rule. The next 160 frames are unlabelled for fitting. Their annotation
residuals are used only after the fit has been written out.
"""

from __future__ import annotations

import json
import sys
from functools import lru_cache

import numpy as np

from experiments.adapt import capture as old
from experiments.adapt import panels as archive
from experiments.l4.common import finish
from experiments.single.dataset import labels

from .. import models, peers, responses
from ..common import OUT, digest, save
from ..reserve import statistics as st
from . import evaluate as study
from . import one, pool

REPORT = OUT / "explore/transfer"
N = 160
ORDER = (
    "zero",
    "half",
    "relative",
    "corrected",
    "corrected16",
    "family_prior",
    "direct16",
    "direct160",
    "by_size",
)
BINS = np.array([0.0, 8.0, 14.0, 22.0, 38.0, 64.0, 128.0, 240.0])


@lru_cache(maxsize=40)
def detections(k):
    predictions = responses.load(k, "real")
    return {key: peers.decoded(k, x)[0] for key, x in predictions.items()}


def median(x):
    if not len(x):
        raise ValueError("No calibration support")
    return np.median(x, axis=0)


def supervised(pairs, gt):
    signed = []
    for name, p in pairs:
        b = gt[name]
        b = b[(b[:, 4] == 0) & (b[:, 2] > 0) & (b[:, 3] > 0), :4]
        if not len(b) or not len(p):
            continue
        overlap = pool.iou(p, b)
        j = overlap.argmax(1)
        use = np.flatnonzero(overlap.max(1) >= 0.4)
        use = use[np.unique(j[use], return_index=True)[1]]
        if not len(use):
            continue
        u = p[use].astype("d")
        t = b[j[use]].astype("d")
        delta = t[:, :2] - u[:, :2] + 0.5 * (t[:, 2:4] - u[:, 2:4])
        signed.append(np.column_stack([delta, np.sqrt(u[:, 2] * u[:, 3])]))
    z = np.concatenate(signed)
    baseline = median(z[:, :2])
    group = np.searchsorted(BINS, z[:, 2], side="right") - 1
    loc = []
    for i in range(len(BINS)):
        x = z[group == i, :2]
        loc.append(median(x) if len(x) >= 30 else baseline)
    return {"pairs": len(z), "shift": baseline.tolist(), "bins": np.array(loc).tolist()}


def agreement(k, ref, conventions):
    difference = []
    source = []
    sparse = []
    image = []
    for index, (name, p) in enumerate(list(detections(k).items())[N:]):
        if not len(p):
            continue
        q = np.full((len(p), len(ref), 2), np.nan)
        for a, peer in enumerate(ref):
            t = detections(peer)[name]
            ii, jj = peers.mutual(p, t)
            q[ii, a] = t[jj, :2] - p[ii, :2] + 0.5 * (t[jj, 2:4] - p[ii, 2:4])
        valid = np.isfinite(q[:, :, 0]).sum(1) >= 4
        if not valid.any():
            continue
        d = q[valid]
        prior = [conventions[m]["160"]["shift"] for m in ref]
        prior16 = [conventions[m]["16"]["shift"] for m in ref]
        difference.append(np.nanmedian(d, axis=1))
        source.append(np.nanmedian(d + prior, axis=1))
        sparse.append(np.nanmedian(d + prior16, axis=1))
        image.append(np.full(len(d), index))
    if not difference:
        return {
            "pairs": 0,
            "frames": 0,
            "relative": [0.0, 0.0],
            "corrected": [0.0, 0.0],
            "corrected16": [0.0, 0.0],
        }
    return {
        "pairs": sum(map(len, difference)),
        "frames": len(image),
        "relative": median(np.vstack(difference)).tolist(),
        "corrected": median(np.vstack(source)).tolist(),
        "corrected16": median(np.vstack(sparse)).tolist(),
    }


def split_labels(start, stop):
    names = list(detections("y7"))[start:stop]
    gt = labels()
    return {k: gt[k] for k in names}


def fit():
    if (REPORT / "rules.json").exists():
        raise FileExistsError("Hold the fitted proposals fixed")
    gt = split_labels(0, N)
    calibrators = {}
    for k in sorted(models.FILES):
        pairs = list(detections(k).items())[:N]
        if list(gt) != [p[0] for p in pairs]:
            raise ValueError("Warped frame order")
        calibrators[k] = {str(j): supervised(pairs[:j], gt) for j in (16, N)}
    records = {}
    for k in sorted(models.FILES):
        refs = peers.peers(k)
        if any(models.family(m) == models.family(k) for m in refs):
            raise ValueError("Target family leaked")
        a = agreement(k, refs, {m: calibrators[m] for m in refs})
        a.update(
            family=models.family(k),
            weights=digest(models.FILES[k]),
            refs=refs,
            family_prior=median(
                [calibrators[m]["160"]["shift"] for m in refs]
            ).tolist(),
            direct16=calibrators[k]["16"]["shift"],
            direct160=calibrators[k]["160"]["shift"],
            by_size=calibrators[k]["160"]["bins"],
            zero=[0.0, 0.0],
            half=[-0.5, 0.0],
        )
        records[k] = a
        print(
            k,
            a["pairs"],
            np.round(a["relative"], 2),
            np.round(a["corrected"], 2),
            np.round(a["direct160"], 2),
            flush=True,
        )
    save(
        REPORT / "rules.json",
        {
            "stage": "Exploration. Public WIDER training photos. No final evaluation data.",
            "source": "Labelled first 160 frames only for teachers, next 160 unlabelled target/reference responses.",
            "source_count": N,
            "queries": N,
            "bins": BINS.tolist(),
            "code": digest(__file__),
            "models": records,
        },
    )


def forecast():
    rows = json.loads((REPORT / "rules.json").read_text())["models"]
    gt = split_labels(N, 2 * N)
    truth = {k: supervised(list(detections(k).items())[N:], gt) for k in rows}
    keys = sorted(set(rows) - {"y5p"})
    fam = {k: r["family"] for k, r in rows.items()}

    def balanced(v):
        return st.balanced(dict(zip(keys, v, strict=True)), keys, fam)

    t = np.array([truth[k]["shift"] for k in keys])
    estimates = {}
    for a in ORDER[:-1]:
        x = np.array([rows[k][a] for k in keys])
        resid = (t - balanced(t)) - (x - balanced(x))
        s = []
        for j in range(2):
            obs = t[:, j]
            q = x[:, j]
            mse = float(balanced((q - obs) ** 2))
            active = np.abs(q) > 1.0e-6
            s.append(
                {
                    "axis": "xy"[j],
                    "weighted_rmse_px": float(np.sqrt(mse)),
                    "weighted_r2_against_zero": 1.0 - mse / float(balanced(obs**2)),
                    "weighted_relative_r2": float(
                        1.0
                        - balanced(resid[:, j] ** 2)
                        / balanced((obs - balanced(obs)) ** 2)
                    ),
                    "same_sign": int((q * obs > 0).sum()),
                    "active": int(active.sum()),
                    "models": len(keys),
                    "shift_model_median": float(np.median(q)),
                }
            )
        estimates[a] = s
        print(
            a,
            [
                (
                    round(y["weighted_rmse_px"], 4),
                    round(y["weighted_relative_r2"], 3),
                    y["same_sign"],
                )
                for y in s
            ],
            flush=True,
        )
    save(
        REPORT / "forecast.json",
        {
            "lock": digest(REPORT / "rules.json"),
            "scope": "Within-domain matched probes. No held-out AP claim. All 26 non-derived models, 9 families.",
            "truth": truth,
            "estimates": estimates,
        },
    )


def translate(p, r, a):
    if a == "zero":
        return p
    y = p.copy()
    if a == "by_size":
        size = np.sqrt(np.prod(p[:, 2:4].clip(0.001), axis=1))
        bins = np.searchsorted(BINS, size, side="right") - 1
        y[:, :2] += np.array(r[a])[bins]
    else:
        y[:, :2] += r[a]
    return y


def archived():
    meta, net = study.params("single01")
    conf = json.loads((REPORT / "rules.json").read_text())["models"]
    sizes = one.medians()
    metric = {}
    for i, s in enumerate(archive.SPLITS):
        gt = archive.ground_truth(s)
        rows, _, _ = old.load("y7", s)
        wh = {k: r["wh"] for k, r in archive.table(s).items()}
        output = {}
        for key, x in rows.items():
            p = finish(models.replay("y7", x))[:, :5]
            for a, y in one.predict(p, *wh[key], net, sizes, True).items():
                output.setdefault("base" if a == "original" else a, {})[key] = y
            for a in ORDER[2:]:
                output.setdefault(a, {})[key] = translate(p, conf["y7"], a)
        tests = ("learned", "fixed", "relative", "corrected", "direct160")
        flags = {a: False for a in tests}
        table, _ = st.pair(output, gt, st.weights(len(gt), 54122 + i), flags, tests)
        metric[s] = table
        print(
            s,
            [
                (a, round(table[a]["delta_pp"], 4), round(table[a]["delta75_pp"], 4))
                for a in tests
            ],
            flush=True,
        )
    save(
        REPORT / "archived.json",
        {
            "scope": "Previously used external panels, exploration only",
            "model": meta["sha256"],
            "panels": metric,
        },
    )


if __name__ == "__main__":
    for arg in sys.argv[1:]:
        {"fit": fit, "forecast": forecast, "archive": archived}[arg]()
