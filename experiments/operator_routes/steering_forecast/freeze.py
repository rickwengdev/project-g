"""Freeze record: python -m ...freeze writes it once; every confirmation step refuses to run unless it still matches.

python -m ...freeze amend "REASON" records later code changes in amendments.json and leaves the first record as it is.
"""

import hashlib
import json
import sys
import time

from . import forecast as fc

RECORD = fc.REPORT / "freeze.json"
AMENDMENTS = fc.REPORT / "amendments.json"
PLAN = fc.HERE / "PLAN.md"
CHOICES = dict(
    layers=[3, 6, 9], doses=[0.3, 0.6, 1.0], small_dose=0.05, k=[1, 4, 8], prompt_groups=8, directions_per_layer=24,
    judged_k=[1, 4], bootstrap="5,000 crossed resamples of directions and prompt groups, percentile, seed 0",
    prompts="group g owns test rows 2kg to 2k(g+1); raw k uses the first k of them, raw 2k all of them",
    truth="mean over the test sequences outside the prompts an arm steers, so S2 has its own truth",
    fitted_arms="least mean log relative error over dev directions, groups and k; grid -0.50 to 2.00 step 0.01",
    kl="mean over 64 fixed test positions, then geometric mean over directions and groups",
    extra_arms="X1 and X2 give S6 and S7 the same fitted coefficient S10 gives S3; they enter no decision")


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def hashes():
    files = [*sorted(fc.HERE.glob("*.py")), fc.HERE / "blocks.json", fc.HERE.parent / "common/gpt2.py", fc.REPORT / "coefficients.json"]
    return {str(p.relative_to(fc.ROOT)): digest(p) for p in files}


def changes():
    """Files that differ from the freeze record with every amendment applied."""
    known = json.loads(RECORD.read_text())["sha256"]
    for step in json.loads(AMENDMENTS.read_text()) if AMENDMENTS.exists() else []:
        known |= step["sha256"]
    return {k: v for k, v in hashes().items() if known.get(k) != v}


def require():
    record, changed = json.loads(RECORD.read_text()), sorted(changes())
    assert not changed and record["plan_sha256"] == digest(PLAN), f"changed after the freeze: {changed}"


def amend(reason):
    past = json.loads(AMENDMENTS.read_text()) if AMENDMENTS.exists() else []
    past.append(dict(time=time.strftime("%Y-%m-%dT%H:%M:%S%z"), reason=reason, confirmation_seen=True, sha256=changes()))
    AMENDMENTS.write_text(json.dumps(past, indent=1))
    print(AMENDMENTS, past[-1])


def main():
    assert not RECORD.exists(), "already frozen"
    plan = digest(PLAN)
    assert plan == (fc.REPORT / "plan.sha256").read_text().split()[0]
    record = dict(time=time.strftime("%Y-%m-%dT%H:%M:%S%z"), plan_sha256=plan, sha256=hashes(), choices=CHOICES,
                  coefficients=json.loads((fc.REPORT / "coefficients.json").read_text()))
    RECORD.write_text(json.dumps(record, indent=1))
    print(RECORD, record["time"], len(record["sha256"]), "files")


if __name__ == "__main__":
    amend(sys.argv[2]) if sys.argv[1:2] == ["amend"] else main()
