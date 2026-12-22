"""How precisely does the frozen comparison resolve a practical reversal?"""

from __future__ import annotations

import statistics

from .sources import REPORT, digest, read, seal

EPS = 1.0e-8
MARGIN = 0.10


def permits(lo, hi, direction, margin=MARGIN):
    """Exist x,y with s*x >= m, s*y <= -m and all x,y,y-x bands respected?"""
    if direction not in (1, -1) or margin < 0 or len(lo) != 3 or len(hi) != 3:
        raise ValueError("Invalid band request")
    if any(a > b for a, b in zip(lo, hi, strict=True)):
        raise ValueError("Reversed interval")
    if direction < 0:
        lo, hi = [-x for x in hi], [-x for x in lo]
    xlo, xhi = max(lo[0], margin), hi[0]
    ylo, yhi = lo[1], min(hi[1], -margin)
    return bool(
        xlo <= xhi and ylo <= yhi and max(lo[2], ylo - xhi) <= min(hi[2], yhi - xlo)
    )


def assess(rows):
    detail = []
    bands = []
    for row in rows:
        bounds = list(zip(row["lower"], row["upper"], strict=True))
        bands.extend((hi[i] - lo[i]) / 2 for lo, hi in bounds for i in (0, 1))
        directions = [
            s for s in (-1, 1) if all(permits(lo, hi, s) for lo, hi in bounds)
        ]
        raw = [abs(v) for values in row["values"] for v in values[:2]]
        detail.append(
            {
                "key": row["key"],
                "direction_allowed": directions,
                "observed_margin": min(raw) if row["replicated"] else None,
            }
        )
    return {
        "pairs": detail,
        "allowed": sum(bool(d["direction_allowed"]) for d in detail),
        "median_halfwidth": statistics.median(bands),
        "min_halfwidth": min(bands),
        "max_halfwidth": max(bands),
        "best_replicated_margin": max(
            (d["observed_margin"] for d in detail if d["observed_margin"] is not None),
            default=None,
        ),
    }


def envelopes(rows):
    def stable(iv):
        return iv[0] > EPS or iv[1] < -EPS

    out = {}
    for rule in ("global", "by_class", "independent"):
        bounds = [[row["policies"][p][rule] for p in "AB"] for row in rows]
        out[rule] = {
            "stable_both": sum(all(map(stable, r)) for r in bounds),
            "stable_by_split": [sum(stable(r[j]) for r in bounds) for j in (0, 1)],
            "median_width": statistics.median(hi - lo for r in bounds for lo, hi in r),
        }
    return out


def build():
    main = read(REPORT / "result.json")
    bounds = read(REPORT / "envelope.json")
    pairs = main["all"]["sama_AP75"]
    return {
        "role": "After unsealing. Local feasibility within the simultaneous bands for one pair at a time. Different true magnitudes allowed by panel, sign assignment held fixed. No probability, equivalence test or simultaneous feasibility across pairs.",
        "main": digest(REPORT / "result.json"),
        "extra": digest(REPORT / "envelope.json"),
        "threshold": MARGIN,
        "direction": "Sign of the original COCO gap",
        "groups": {g: assess(pairs[g]["details"]) for g in ("within", "across")},
        "sensitivity": {
            q: {g: envelopes(item["pairs"]) for g, item in by_group.items()}
            for q, by_group in bounds["results"].items()
        },
    }


if __name__ == "__main__":
    value = build()
    seal(REPORT / "resolution.json", value)
    print(
        {k: (v["allowed"], v["median_halfwidth"]) for k, v in value["groups"].items()}
    )
