"""Fit using only previously curated train identities and separate calibration records."""

import json

from scipy.linalg import cho_factor, cho_solve

from dataset import partitions
from engine import DATA, MODELS, REPORTS, np
from model import representation
from portrait import portrait_features
from protocol import trials
from train import cutoff, fit_id, open_scores
from train_portrait import error_by_age


def age_regressor(x, y, tr, tune, cal, weights):
    mean = x[tr].mean(0, dtype=np.float64)
    std = x[tr].std(0, dtype=np.float64).clip(1e-6)
    train = (x[tr] - mean) / std
    best = np.inf
    candidates = []
    for balance in (0.0, 0.5, 1.0):
        w = (1 - balance) + balance * weights
        center = np.average(train, axis=0, weights=w)
        age = np.average(y[tr], weights=w)
        a = (train - center) * np.sqrt(w[:, None])
        b = (y[tr] - age) * np.sqrt(w)
        gram = a.T @ a
        rhs = a.T @ b
        for alpha in (500, 1200, 2400, 4000, 8000):
            matrix = gram.copy()
            matrix.flat[:: len(matrix) + 1] += alpha
            coeff = cho_solve(cho_factor(matrix), rhs)
            vector = coeff / std
            bias = age - center @ coeff - mean @ vector
            pred = (x[tune] @ vector + bias).clip(0, 110)
            mae, macro = error_by_age(y[tune], pred)
            loss = 0.55 * mae + 0.45 * macro
            config = {"mae": mae, "macro_mae": macro, "balance": balance, "alpha": alpha}
            candidates.append(config)
            if loss < best:
                best = loss
                choice = config
                params = {"age_weights": vector, "age_bias": bias}
    err = np.abs(y[cal] - (x[cal] @ params["age_weights"] + params["age_bias"]).clip(0, 110))
    params["radius"] = float(np.sort(err)[int(np.ceil(0.9 * (len(cal) + 1))) - 1])
    return params, {"chosen": choice, "tuning": candidates, "radius": params["radius"]}


def load_cache():
    with np.load(DATA / "silicon.npz") as f, np.load(DATA / "portraits.npz") as labels:
        if not np.array_equal(f["hashes"], labels["hashes"]):
            raise ValueError("Expected identical source photos")
        return labels["ids"], labels["ages"], f["v"], f["z"], f["valid"]


def train():
    ids, y, v, z, valid = load_cache()
    train_rows, tune, cal, _ = partitions(ids)
    with np.load(DATA / "curated.npz") as src, np.load(DATA / "silicon.npz") as data:
        rows = src["rows"]
        if not (np.isin(rows, train_rows).all() and np.array_equal(data["hashes"][rows], src["hashes"])):
            raise ValueError("Contaminated training set")
        tr = rows[valid[rows]]
        weights = src["weights"][valid[rows]]
    tune, cal = tune[valid[tune]], cal[valid[cal]]
    ident, training = fit_id(v, ids, tr, tune)
    desc = representation(v, ident["center"], ident["projection"], ident["q_mean"], ident["q_std"])
    sim, truth = open_scores(desc, next(trials(ids)), valid, ident["pair_weights"])
    impostor = sim[truth < 0].max(1)
    operating = cutoff(impostor, 0.005)
    reference = cutoff(impostor, 0.01)
    age, age_report = age_regressor(portrait_features(v, z), y, tr, tune, cal, weights)
    report = {
        "identity": training,
        "age": age_report,
        "threshold": operating,
        "threshold_1pct": reference,
        "train_photos": len(tr),
        "cal_impostors": len(impostor),
    }
    np.savez(
        MODELS / "project_g_silicon.npz", **ident, **age, threshold=operating, threshold_1pct=reference
    )
    (REPORTS / "silicon_train.json").write_text(json.dumps(report, indent=2) + "\n")
    print(len(tr), operating, reference, age_report["chosen"])


if __name__ == "__main__":
    train()
