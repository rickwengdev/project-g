"""Preserve the pre-score source file. Compare the axes sequence as stored in JSON."""

import json
import sys

from . import envelope as e


def verify():
    snapshot = e.read(e.EXTRA)
    original = e.spec()
    if (
        snapshot != json.loads(json.dumps(original))
        or tuple(snapshot["axes"]) != e.AXES
    ):
        raise ValueError("Supplemental plan or files changed")
    # AXES is metadata only. The numerical rules and the existing seal are identical.
    e.AXES = list(e.AXES)
    if e.spec() != snapshot:
        raise ValueError("Change beyond sequence type")


if __name__ == "__main__":
    verify()
    e.main("--wait" in sys.argv)
