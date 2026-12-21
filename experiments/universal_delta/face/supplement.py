"""Read one verified metadata snapshot per domain, then run the locked estimator.

The locked score code also looks up a frame's shape during each separate
box transform. Use a temporary read-only view of that table. All predictions,
image identities, model weights, labels, coefficients and scores remain the
original inputs. Recheck the source table and every primary score at exit.
"""

from __future__ import annotations

from ..common import digest, read, save
from . import external as ext
from . import policy, policy_score


class Snapshot:
    def __init__(self, reader, domain):
        self._reader = reader
        self._key = domain
        self._one = reader.table(domain)

    def table(self, split):
        if split != self._key:
            raise ValueError("Wrong metadata scope")
        return self._one

    def check(self):
        if self._one != self._reader.table(self._key):
            raise ArithmeticError("Mutable data between fit and evaluation")

    def __getattr__(self, k):
        return getattr(self._reader, k)


def run():
    record = read(ext.REPORT / "confirm.json")
    config = policy_score.sealed()
    reader, entries = ext.state("confirm")
    if record["gate"] != digest(reader.GATE):
        raise ValueError("Other confirmation")
    for i, s in enumerate(ext.SPLITS):
        view = Snapshot(reader, s)
        policy_score.panel(s, i, config, record, view, entries)
        view.check()
    # The signed evaluator reads the per-cell draws back, rechecks their
    # hashes and repeats all comparisons using the original reader.
    policy_score.main()
    save(
        ext.REPORT / "reuse.json",
        {
            "fit": digest(policy.RULES),
            "study": digest(ext.REPORT / "confirm.json"),
            "supplement": digest(ext.REPORT / "policy_confirm.json"),
            "reader_cache": digest(__file__),
            "scope": "Metadata snapshots verified before and after each of the four domains.",
        },
        once=True,
    )


if __name__ == "__main__":
    run()
