"""Exercise the local box-rule command without a camera or an identity database."""

import json
import subprocess
from itertools import islice
from pathlib import Path
from tempfile import TemporaryDirectory

import cv2
import numpy as np

from experiments.selective import responses

from ..common import BASE, DATA, digest, save
from . import box_rule, deploy, external, fewshot


def call(*args, refused=False):
    r = subprocess.run(
        [str(BASE / "face"), *args],
        cwd=BASE,
        check=False,
        timeout=130,
        capture_output=True,
        text=True,
    )
    if refused:
        if r.returncode == 0:
            raise ValueError("Expected rejection")
        return None
    if r.returncode:
        raise ValueError(r.stderr[-460:])
    return json.loads(r.stdout)


def main():
    with TemporaryDirectory(dir=DATA) as tmp:
        d = Path(tmp)
        net = deploy.detector("yunet", "base")
        manifest = d / "examples.jsonl"
        path = d / "rule.json"
        rows = []
        injections = {"delta": [0.08, -0.06, 0.12, 0.15]}
        with manifest.open("w") as f:
            for n, (_, im) in enumerate(islice(responses.images("real"), 13)):
                file = d / f"scene_{n}.png"
                if not cv2.imwrite(str(file), im):
                    raise OSError("Temporary image")
                if n == 12:
                    break
                pred = net(im)
                chosen = pred[(pred[:, 4] >= 0.65) & (pred[:, 2:4] >= 5).all(1)]
                moved = fewshot.apply(chosen, injections)
                sample = {
                    "image": file.name,
                    "boxes_xywh": moved[:, :4].tolist(),
                    "scene": f"sample{n}",
                }
                f.write(json.dumps(sample) + "\n")
                rows.append((str(n), pred, moved[:, :4].astype("d")))
        command = ("calibrate-boxes", manifest, "--backbone", "yunet", "--out", path)
        result = call(*command)
        np.testing.assert_allclose(
            result["delta"],
            box_rule.estimate(rows, "yunet")["delta"],
            rtol=0.0,
            atol=1.0e-8,
        )
        if result["status"] != "applied" or "scene_" in path.read_text():
            raise ValueError("No update or unneeded photo name in output")
        call(*command, refused=True)
        call("detect", file, "--box-rule", path, "--backbone", "y7", refused=True)
        call(
            "detect", file, "--box-rule", path, "--variant", "delta-grid", refused=True
        )
        original = call(
            "detect",
            file,
            "--backbone",
            "yunet",
            "--variant",
            "delta-base",
            "--threshold",
            ".2",
        )
        adjusted = call("detect", file, "--box-rule", path, "--threshold", ".2")
        if not original or len(original) != len(adjusted):
            raise ValueError("Unexpected count")
        assert all(
            x["detection"] == y["detection"]
            for x, y in zip(original, adjusted, strict=True)
        )
        moved = sum(
            t["box_xyxy"] != v["box_xyxy"]
            for t, v in zip(original, adjusted, strict=True)
        )
        assert moved > 0
        save(
            external.REPORT / "cli_check.json",
            {
                "calibration": result,
                "synthetic_delta": injections["delta"],
                "condition": "Synthetic geometry injection on twelve public WIDER training photos and one different test training photo. Not AP evidence.",
                "checks": {
                    "overwrite_refused": True,
                    "wrong_model_refused": True,
                    "repeated_update_refused": True,
                    "scores_unchanged": True,
                    "candidates": len(original),
                    "changed": moved,
                },
                "source": digest(box_rule.__file__),
                "cli": digest(BASE / "app.py"),
            },
            once=True,
        )
        print("checks", result["matches"], len(original), moved)


if __name__ == "__main__":
    main()
