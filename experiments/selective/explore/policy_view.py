"""Standalone HTML for the eleven artificial annotation policies, no photographs."""

import json
from pathlib import Path

from . import evaluate as study


def build():
    def load(name):
        return json.loads((study.REPORT / f"{name}.json").read_text())

    single = load("policy_sensitivity")["conditions"]
    fusion = load("paired_decision")["fusion_conditions"]
    check = load("check_policy")["conditions"]
    assert list(single) == list(fusion) == list(check)
    payload = {}
    for k in single:
        a, b, c = single[k], fusion[k], check[k]
        payload[k] = {
            "single": [a["global_pct"], a["learned_pct"], a["simultaneous_band_pp"]],
            "fusion": [b["first_pct"], b["second_pct"], b["simultaneous_band_pp"]],
            "ap50": [c["dynamic"][2], c["v2"][2], None],
        }
        assert abs(b["delta_pp"] - c["delta_pp"][-1]) < 1.0e-8
    source = Path(__file__).with_name("policy_view.html")
    html = source.read_text().replace("__DATA__", json.dumps(payload, allow_nan=False))
    (study.REPORT / "policy_view.html").write_text(html)


if __name__ == "__main__":
    build()
