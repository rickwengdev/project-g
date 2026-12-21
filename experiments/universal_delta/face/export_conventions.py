"""Recreate the direct 16/64 primary-label rules as deployable JSON records."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile, ZipInfo

import numpy as np

from ..common import BASE, digest, read, save
from . import box_rule as api
from . import external as ext
from . import fewshot

TARGET = BASE / "output/universal_delta/box-rules.zip"


def export():
    origin, entries = ext.state("primary")
    check = read(ext.REPORT / "confirm.json")
    pinned = fewshot.sealed()
    records = {}
    for s in ext.SPLITS:
        gt = origin.ground_truth(s)
        rows = origin.table(s)
        order = fewshot.ids(rows, s)
        for k in entries:
            p = ext.load(origin, k, s)
            for n in fewshot.BUDGETS:
                samples = [
                    (rows[name]["scene"], p[name], gt[name][0][gt[name][1]])
                    for name in order[:n]
                ]
                rule = api.estimate(samples, k)
                expected = pinned[s]["models"][k]["direct" + str(n)]
                np.testing.assert_array_equal(rule["delta"], expected["delta"])
                if (rule["status"] != "applied") != expected["refused"]:
                    raise ValueError("Other decision")
                rule.update(
                    domain=s,
                    calibration_backend="Core ML + CPU",
                    calibration_id=pinned[s]["prefix_sha256"][str(n)],
                    research_only=True,
                )
                records[f"{s}-{k}-{n}.json"] = json.dumps(
                    rule, ensure_ascii=False, indent=2, allow_nan=False
                ).encode()
        print(
            "verified",
            s,
            len(entries) * 2,
            check["panels"][s]["averages"]["direct16"]["ap"],
            flush=True,
        )
    records["README.md"] = (Path(__file__).parent / "BOX.md").read_bytes()
    with ZipFile(TARGET, "w", ZIP_DEFLATED) as archive:
        for filename, blob in records.items():
            info = ZipInfo(filename, (2026, 12, 21, 0, 0, 0))
            info.compress_type = ZIP_DEFLATED
            archive.writestr(info, blob)
    with ZipFile(TARGET) as archive:
        if (
            archive.testzip()
            or len(archive.namelist()) != 1 + len(ext.SPLITS) * len(entries) * 2
        ):
            raise ValueError("Truncated package")
    save(
        ext.REPORT / "rules_export.json",
        {
            "fitted": digest(fewshot.PIN),
            "verified": digest(ext.REPORT / "confirm.json"),
            "program": digest(__file__),
            "archive": digest(TARGET),
            "bytes": TARGET.stat().st_size,
            "records": len(records) - 1,
            "catalog": hashlib.sha256(b"".join(records.values())).hexdigest(),
        },
    )


if __name__ == "__main__":
    export()
