"""Freeze the plan, every script and the development choices; confirmation code refuses to run without it."""

import hashlib
import json
import sys
from datetime import datetime
from pathlib import Path

from . import files

HERE = Path(__file__).parent
ROOT = HERE.parents[2]
REPORT = ROOT / "reports/operator_routes/prior_damping"
FREEZE = REPORT / "freeze.json"
SHARED = [
    *(HERE.parent / "common" / f"{k}.py" for k in ("series", "images", "mobilenet", "gpt2")),
    *(ROOT / "experiments" / k for k in ("universal_delta/prior.py", "universal_delta/bench.py", "cvrm/train.py")),
]


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def hashes():
    own = [*sorted(HERE.glob("*.py")), HERE / "blocks.json", HERE / "DEVIATIONS.md"]
    return {str(p.relative_to(ROOT)): digest(p) for p in (*own, *SHARED)}


def require(group):
    """Confirmation data may be touched only by the frozen scripts."""
    if group != "confirm":
        return
    frozen = json.loads(FREEZE.read_text())["scripts"]
    changed = [k for k, v in hashes().items() if k.endswith(".py") and frozen.get(k) != v]
    if changed:
        raise SystemExit(f"changed since the freeze: {changed}")


def main(choices):
    if FREEZE.exists():
        raise SystemExit("already frozen")
    plan = digest(HERE / "PLAN.md")
    assert plan in (REPORT / "plan.sha256").read_text()
    files.save_json(FREEZE, {
        "time": datetime.now().astimezone().isoformat(timespec="seconds"), "plan_sha256": plan,
        "choices": choices, "scripts": hashes(), "development": digest(REPORT / "dev_result.json"),
    })


if __name__ == "__main__":
    main(json.loads(Path(sys.argv[1]).read_text()))
