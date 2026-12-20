"""Exposure of an accepted rule, separate from nominal axis count and all AP scoring."""

from __future__ import annotations

import numpy as np
import onnxruntime as ort

from experiments.selective.common import digest, save
from experiments.selective.fields import generate
from experiments.selective.public.pg_models import METHODS, physical

from . import calibration, study
from . import models as m
from .verify import compare
from .views import prepare


def measure(k, entry):
    accepted = [a for a in METHODS if not entry[a]["abstain"]]
    if not accepted:
        return {"accepted": []}
    result = {"accepted": accepted, "calibration": {}}
    selected = {}
    for domain in calibration.COUNT:
        table = calibration.load(k, domain)
        stats = {}
        for a in accepted:
            t = np.asarray(entry["theta"][a], "d")
            record = {
                "frames": len(table),
                "admitted": 0,
                "moved_rows": 0,
                "active_frames": 0,
                "max_xywh_px": 0.0,
            }
            examples = []
            for name, x in table.items():
                original = m.replay(k, x, m.ZERO)
                edited = m.replay(k, x, t)
                np.testing.assert_array_equal(original[:, 4:], edited[:, 4:])
                delta = np.abs(edited[:, :4] - original[:, :4]).max(1)
                moved = int((delta > 1e-5).sum())
                record["admitted"] += len(original)
                record["moved_rows"] += moved
                record["active_frames"] += int(moved > 0)
                record["max_xywh_px"] = max(
                    record["max_xywh_px"], float(delta.max(initial=0))
                )
                if domain == "field" and moved:
                    examples.append(int(name))
            stats[a] = record
            if domain == "field":
                selected[a] = examples[:4]
        del table
        result["calibration"][domain] = stats
    result["direct"] = {}
    for a in accepted:
        t = np.asarray(entry["theta"][a], "d")
        reference = m.capture(k, coreml=False)
        samples = []
        for i in selected[a]:
            blob, scale = prepare(generate(i), 640, 640)
            x = m.decode(reference.run(blob), scale)
            before = m.replay(k, x, m.ZERO)
            after = m.replay(k, x, t)
            samples.append((blob, scale, before, after))
        del reference
        b = physical(
            entry,
            a,
            m.source(k).read_bytes(),
            lambda name: (study.PATCHES / name).read_bytes(),
        )
        opts = ort.SessionOptions()
        opts.intra_op_num_threads = opts.inter_op_num_threads = 1
        net = ort.InferenceSession(b, opts, providers=["CPUExecutionProvider"])
        del b
        err = np.zeros(2)
        count = 0
        for blob, scale, before, after in samples:
            direct = m.replay(k, m.decode(net.run(None, {"images": blob}), scale))
            err = np.maximum(err, compare(after, direct))
            count += int((np.abs(after[:, :4] - before[:, :4]).max(1) > 1e-5).sum())
        if not count or err[0] > 0.02 or err[1] > 0.0002:
            raise ValueError("No active parity witnesses")
        result["direct"][a] = {
            "synthetic_indices": selected[a],
            "active_rows": count,
            "max_xywh_score_error": err.tolist(),
        }
    return result


def run():
    f = study.verify()
    out = {
        "scope": "Calibration proposal coverage, no labels. First four synthetic fields with a nonzero step for direct CPU parity.",
        "freeze": digest(study.FREEZE),
        "models": {k: measure(k, v) for k, v in f["models"].items()},
    }
    save(m.OUT / "coverage.json", out)
    print(out, flush=True)


if __name__ == "__main__":
    run()
