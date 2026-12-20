"""Isolate rank and localization improvements without increasing proposal volume."""

import json

import numpy as np
from scipy.special import expit

from experiments.direction.metrics import PROXIES, external_sample

from .common import OUT, PANELS, ROOT
from .replay import predict, read


def fixed_candidates(rows, delta):
    # A correction may move logits across the 0.05 gate. Freeze admission
    # first, so new boxes cannot masquerade as an improvement in ranking.
    corrected = []
    for l, (xy, z) in enumerate(rows):
        obj, cls = expit(z[:, 4::6]), expit(z[:, 5::6])
        admitted = (z[:, 4::6] > -2.945) & (obj * cls > 0.05)
        moved = z + z @ delta[l, :18] + delta[l, 18]
        moved[:, 4::6][~admitted] = -100
        assert np.array_equal(admitted, expit(moved[:, 4::6]) * expit(moved[:, 5::6]) > 0.05)
        corrected.append((xy, moved))
    return corrected


def main():
    combined = np.load(ROOT / "selected.npy")
    geometry = combined.copy()
    geometry[:, :, 4::6] = 0
    temp = combined - geometry
    effects = {
        "pruned": np.zeros_like(temp),
        "temperature": temp,
        "geometry": geometry,
        "both": combined,
    }
    result = {
        "scope": "Post-selection diagnostic, pruned model proposal IDs frozen before score transformation and NMS. No new images or model selection.",
        "dev": {},
    }
    for domain in PANELS:
        cache, gt = read("pruned", domain, "dev")
        by_arm = {}
        for arm, delta in effects.items():
            preds = {
                k: predict(scale, fixed_candidates(rows, delta)) for k, (scale, rows) in cache.items()
            }
            aps = external_sample(preds, gt, {k: 0 for k in gt}, np.ones((40, 1)))[0]
            by_arm[arm] = dict(zip(PROXIES, aps.tolist(), strict=True))
        result["dev"][domain] = by_arm
    print(json.dumps(result, indent=2))
    (OUT / "fixed_proposals.json").write_text(json.dumps(result, indent=2) + "\n")


if __name__ == "__main__":
    main()
