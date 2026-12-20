"""Pre-registered sample vs. original DARK FACE annotation composition, no model calls."""

import hashlib
import json
from collections import Counter
from zipfile import ZipFile

import numpy as np

from . import assets
from . import panels as p


def summarize(items):
    arr = np.vstack(list(items.values()))
    wh = arr[:, 2:] - arr[:, :2] + 1
    n = np.asarray([len(v) for v in items.values()])
    return {
        "images": len(items),
        "faces": len(arr),
        "mean_faces_per_image": float(n.mean()),
        "counts_quantiles_10_50_90": np.quantile(n, [0.1, 0.5, 0.9]).tolist(),
        "height_quantiles_10_50_90": np.quantile(wh[:, 1], [0.1, 0.5, 0.9]).tolist(),
        "height_lt_20_share": float(np.mean(wh[:, 1] < 20)),
        "height_lt_10_share": float(np.mean(wh[:, 1] < 10)),
        "single_face_images": int((n == 1).sum()),
    }


def run():
    records = p.table("dark")
    failures = Counter()
    eligible = {}
    with ZipFile(assets.DARK) as z:
        names = sorted(
            k
            for k in z.namelist()
            if k.startswith("dark_face/label/") and k.endswith(".txt")
        )
        if len(names) != 6000:
            raise ValueError("Source membership")
        annotated = 0
        for name in names:
            k = name.rsplit("/", 1)[1].split(".", 1)[0]
            header, *values = z.read(name).decode("ascii").strip().splitlines()
            arr = np.array([list(map(int, row.split())) for row in values], dtype="d")
            if arr.shape != (int(header), 4):
                raise ValueError("Count mismatch")
            annotated += len(arr)
            with z.open("dark_face/image/" + k + ".png") as f:
                png = f.read(24)
            if png[:8] != b"\x89PNG\r\n\x1a\n":
                raise ValueError("Unexpected header")
            wh = tuple(int.from_bytes(png[i : i + 4], "big") for i in [16, 20])
            bad = np.any(arr[:, 2:] <= arr[:, :2], axis=1)
            edge = np.any(arr[:, 2:] == wh, axis=1)
            outside = np.any((arr[:, 2:] > wh) | (arr[:, :2] < 0), axis=1)
            if np.any(bad | edge | outside):
                failures.update(
                    degenerate_boxes=int(bad.sum()),
                    ends_at_frame_extent=int(edge.sum()),
                    outside_extent=int(outside.sum()),
                    images=1,
                )
                if k in records:
                    raise ValueError("Invalid frame retained")
                continue
            eligible[k] = arr
            if k in records:
                r = records[k]
                if (
                    list(wh) != r["wh"]
                    or hashlib.sha256(
                        z.read("dark_face/image/" + k + ".png")
                    ).hexdigest()
                    != r["sha256"]
                ):
                    raise ValueError("Image release mismatch")
                b = np.asarray(r["boxes"])
                np.testing.assert_array_equal(
                    np.column_stack([b[:, :2], b[:, :2] + b[:, 2:]]), arr
                )
    if annotated != 50399 or len(eligible) + failures["images"] != 6000:
        raise ValueError("Annotation drift")
    report = {
        "source": {"images": 6000, "annotations": annotated},
        "failures": dict(failures),
        "eligible": summarize(eligible),
        "main": summarize({k: eligible[k] for k in records}),
    }
    (assets.OUT / "annotation_shift.json").write_text(
        json.dumps(report, indent=2) + "\n"
    )
    print(report)


if __name__ == "__main__":
    run()
