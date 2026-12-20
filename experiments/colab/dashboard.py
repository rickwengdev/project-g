"""Self-contained, aggregate-only control and training viewer."""

import json
from pathlib import Path

from .analysis_report import LABELS, OUT, read


def render():
    stems = (
        "ablation",
        "training",
        "timing",
        "wider",
        "oi",
        "ufdd",
        "graph",
        "selector",
        "guard",
        "contrasts",
        "fixed_training",
        "nodistill_training",
        "trained_mechanism",
        "initial_mechanism",
        "audit_wider",
        "audit_oi",
        "audit_ufdd",
    )
    data = {k: read(k) for k in stems}
    data["labels"] = LABELS
    template = Path(__file__).with_name("dashboard.html").read_text()
    (OUT / "comparison.html").write_text(
        template.replace(
            "__RESULTS__", json.dumps(data, ensure_ascii=False, allow_nan=False).replace("<", r"\u003c")
        )
    )


if __name__ == "__main__":
    render()
