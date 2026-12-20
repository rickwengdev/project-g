"""Nonzero folding stress test, including heads which always abstained in calibration."""

import json
from itertools import islice
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from .. import responses
from ..common import HERE, digest, save
from . import fit, law, shift, verify


def run():
    pictures = list(islice(responses.images("real"), 6))
    totals = {}
    for k in sorted(shift.FILES):
        rng = np.random.default_rng(830017)
        shape = (len(law.structure(k)[0]), 2, int(np.prod(law.data_layout(k))))
        random = rng.normal(0, 0.003, size=shape)
        random[:, :, -1] = 0.017
        if law.kind(k) == "anch":
            random[:, :, 5::6] = 0.017
        with TemporaryDirectory(dir=shift.LOCATION) as d:
            path = fit.compile_model(k, random, Path(d) / "test.onnx")
            net = verify.detect(k, path)
            probes = shift.get(k, "real")
            err = np.zeros(2)
            rows = 0
            diff = 0
            for key, im in pictures:
                base = probes[key]
                first = shift.replay(k, base)
                np.testing.assert_array_equal(
                    first,
                    law.replay(k, base, 640 / max(im.shape[:2]), np.zeros_like(random)),
                )
                exp = law.replay(k, base, 640 / max(im.shape[:2]), random)
                actual = shift.replay(k, net(im))
                if len(exp) != len(actual):
                    diff += 1
                    continue
                if len(first):
                    d = abs(actual - exp)
                    err = np.maximum(err, [d[:, :4].max(), d[:, 4].max()])
                    rows += len(d)
            del net
            totals[k] = {
                "compared": rows,
                "different_counts": diff,
                "max_px": err[0],
                "max_score": err[1],
                "ok": bool(rows and diff <= 1 and err[0] < 0.05 and err[1] < 0.0002),
            }
            print(k, rows, diff, err, totals[k]["ok"], flush=True)
    save(
        shift.REPORT / "roundtrip.json",
        {
            "files": verify.source_hashes(),
            "test": digest(HERE / "transport/roundtrip.py"),
            "source": "First six WIDER training-fit probe images. No annotation read. No held-out access.",
            "cases": totals,
            "pass": all(x["ok"] for x in totals.values()),
        },
    )
    if not all(x["ok"] for x in totals.values()):
        raise ValueError(json.dumps([k for k, t in totals.items() if not t["ok"]]))


if __name__ == "__main__":
    run()
