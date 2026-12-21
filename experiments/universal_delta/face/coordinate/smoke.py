"""Run both the actual and counterfactual branches before submitting a full sweep."""

import json
import sys
from itertools import islice
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import numpy as np

from experiments.selective import models, responses
from experiments.selective.public import pg_metrics, pg_models
from experiments.selective.public import pg_worker as pg

from . import launch, worker


@patch.object(pg_models, "METHODS", ("folded",))
def main(keys):
    files = launch.spec_for(keys)
    spec = json.loads(files["public.json"])
    assert b'METHODS = ("folded",)' in files["pg_models.py"]
    pg.validate_spec(spec, files.__getitem__)
    canvases, shape = zip(
        *(pg_models.center(im) for _, im in islice(responses.images("real"), 3)),
        strict=True,
    )
    labels = [(np.array([[1, 2, 10, 9]], "d"), np.ones((1, 3), bool)) for _ in canvases]
    counts = np.ones((len(labels), 3), dtype=np.int32)
    with TemporaryDirectory() as tmp:
        cpp = Path(tmp) / "nms.cpp"
        cpp.write_bytes(files[cpp.name])
        nms = pg_models.Suppression(cpp, Path(tmp))
        for k in keys:
            e = spec["models"][k]
            e["traces"] = {}
            f = pg.Frames(np.stack(canvases), shape, e["mode"])
            p, assets = worker.run_pair(
                e,
                models.FILES[k],
                files.__getitem__,
                f,
                nms,
                labels,
                counts,
                True,
                float("inf"),
                False,
            )
            for a in worker.ARMS:
                name = k + "_" + a + ".npz"
                values = pg_metrics.unpack(assets[name], True)
                assert len(values["n"]) == len(labels)
            print(k, p["fixed_error"], p["fixed_vs_ideal"], flush=True)


if __name__ == "__main__":
    main(sys.argv[1:] or ["yolo8n", "y5n", "m6n", "scrfd05", "yunet", "yolo11m"])
