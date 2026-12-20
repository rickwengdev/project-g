"""Exercise real enrollment, dual templates and two different faces in one frame."""

import json
import tempfile
from pathlib import Path

import numpy as np

from app import Pipeline
from dataset import DATA, decode, images
from engine import cv2
from protocol import trials

from .assets import OUT


def run(coreml):
    with np.load(DATA / "portraits.npz") as f:
        enrollment, q, y = list(trials(f["ids"]))[1]
    first = q[y == 0][0]
    unknown = q[y < 0][0]
    wanted = {first, unknown, *enrollment[0]}
    examples = {i: decode(r) for i, (_, _, r) in enumerate(images()) if i in wanted}
    with tempfile.TemporaryDirectory() as tmp:
        folder = Path(tmp)
        files = []
        for j, k in enumerate(enrollment[0]):
            p = folder / f"{j}.png"
            if not cv2.imwrite(str(p), examples[k]):
                raise RuntimeError("Bad input")
            files.append(p)
        db = folder / "ephemeral.npz"
        pipe = Pipeline(db, frontier=True, coreml=coreml)
        pipe.enroll("A", files)
        group = Pipeline(db, frontier=True, crowd=True, coreml=coreml, precise_age=True)
        # Margin around the two faces avoids a seam across either target.
        canvas = np.zeros((540, 960, 3), np.uint8)
        for x, k in [(26, first), (506, unknown)]:
            canvas[56:484, x : x + 428] = cv2.resize(examples[k], (428, 428))
        faces = sorted(group.analyze(canvas), key=lambda row: row["box_xyxy"][0])
        result = {
            "subjects": len(faces),
            "mode": "coreml" if coreml else "cpu",
            "states": [f["status"] for f in faces],
            "r100_used": [f.get("r100_used") for f in faces],
            "age_models": [f.get("age_model") for f in faces],
        }
        print(result, flush=True)
        if result["states"] != ["matched", "unknown"] or not all(f.get("age_model") for f in faces):
            raise ValueError("Unexpected integration result")
        (OUT / "integration.json").write_text(json.dumps(result, indent=2) + "\n")


if __name__ == "__main__":
    import sys

    run("--coreml" in sys.argv)
