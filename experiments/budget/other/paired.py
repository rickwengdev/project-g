"""Descriptive, paired image bootstrap for the existing, selection-biased dev panels."""

import json

import numpy as np

from experiments.direction.metrics import PROXIES, external_sample

from .detector import OUT, ROOT
from .fit import DOMAINS, read


def run():
    name = json.loads((OUT / "frozen.json").read_text())["selection"].split("_")[0]
    seed = 8921
    reps = 2000
    result = {"seed": seed, "reps": reps, "unit": "dev image", "selection_adjusted": False}
    for domain in DOMAINS:
        _, gt = read(name, domain, "dev")
        n = len(gt)
        rng = np.random.default_rng(seed)
        counts = np.vstack((np.ones(n), rng.multinomial(n, np.full(n, 1 / n), size=reps)))
        ids = {k: i for i, k in enumerate(gt)}
        ap = []
        for model in (name, "candidate"):
            with np.load(ROOT / f"direct_{model}_{domain}.npz", allow_pickle=False) as z:
                preds = {k: z[k] for k in z.files}
            ap.append(external_sample(preds, gt, ids, counts))
        delta = (ap[1] - ap[0]) * 100
        result[domain] = {
            key: {
                "delta_pp": float(delta[0, k]),
                "ci95_pp": np.percentile(delta[1:, k], [2.5, 97.5]).tolist(),
            }
            for k, key in enumerate(PROXIES)
        }
    (OUT / "paired_dev.json").write_text(json.dumps(result, indent=2) + "\n")
    print(result)


if __name__ == "__main__":
    run()
