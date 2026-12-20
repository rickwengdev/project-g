"""Format amendment for the pinned UFDD mirror. Only its xywh values are normalized."""

import numpy as np


def pixels(gt):
    converted = {}
    for key, (boxes, valid) in gt.items():
        if boxes.ndim != 2 or boxes.shape[1] != 4 or len(boxes) != len(valid):
            raise ValueError("Invalid UFDD shapes")
        if (
            not np.isfinite(boxes).all()
            or np.any(boxes < 0)
            or np.any(boxes[:, :2] + boxes[:, 2:] > 1.00001)
        ):
            raise ValueError("Expected unit-square UFDD xywh")
        converted[key] = (boxes.astype("d") * 384.0, valid)
    return converted
