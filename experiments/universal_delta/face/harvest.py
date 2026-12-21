"""Run the already locked capture calls in isolated native sessions.

Only process boundaries differ from external.run. Core ML switching between
unrelated large graphs failed once on this Mac. All data, graph, score and
output checks remain in the frozen programs.
"""

import subprocess
import sys

from . import external as ext
from . import fewshot


def isolated(stage, skip=()):
    r, entries = ext.state(stage)
    r.verify(check_images=True)
    for k in sorted(ext.ORDER, key=ext.ordered):
        if k in skip:
            continue
        arms = (
            ("base",)
            if k not in entries or entries[k]["refused"]
            else ("base", "folded")
        )
        if all(ext.ready(r, k, s, a) for s in ext.SPLITS for a in arms):
            continue
        cmd = [
            sys.executable,
            "-B",
            "-X",
            "faulthandler",
            "-u",
            "-m",
            __spec__.name,
            "one",
            stage,
            k,
        ]
        for i in range(2):
            result = subprocess.run(cmd, check=False)
            if result.returncode == 0:
                break
            print(
                "Retrying isolated component", stage, k, result.returncode, flush=True
            )
        result.check_returncode()
    for k in skip:
        if not all(ext.ready(r, k, s, "base") for s in ext.SPLITS):
            raise ValueError("A separate high-resolution capture is still missing")
    # The original entry point rechecks its hashes and writes the exact
    # paired fusion banks and output digest after successful collection.
    ext.run(stage, [])


if __name__ == "__main__":
    if sys.argv[1] == "one":
        r, e = ext.state(sys.argv[2])
        ext.capture(r, e, sys.argv[3])
    elif sys.argv[1] == "primary":
        isolated("primary", sys.argv[2:])
        if not fewshot.PIN.exists():
            fewshot.fit()
        fewshot.sealed()
    elif sys.argv[1] == "confirm":
        fewshot.sealed()
        isolated("confirm")
    else:
        raise ValueError("Choose primary or confirm")
