"""A separate research gallery for the conditional R100 re-ranker."""

from hashlib import sha256

import numpy as np

from engine import MODELS, aligned, unit
from model import centroid
from silicon import SiliconHeads

from .assets import SPEC, path
from .external import ArcEncoder
from .identity import combine, uncertain


def joint_template(samples):
    return np.r_[centroid(samples[:, :513]), unit(samples[:, 513:].mean(0))]


class CascadeHeads(SiliconHeads):
    width = 1025

    def __init__(self, coreml=False):
        super().__init__()
        self.encoder = None
        self.coreml = coreml
        self.native_version = self.version
        weights = MODELS / "cascade.npz"
        with np.load(weights, allow_pickle=False) as f:
            if self.version != f["head_version"].item() or f["branch"].item() != "r100_raw":
                raise ValueError("Recalibrate the cascade for these weights")
            self.threshold = float(f["threshold"])
        self.version = sha256(
            (self.version + SPEC["r100"]["sha256"] + "dual-raw-v1").encode()
        ).hexdigest()

    def strong(self, image, face):
        if self.encoder is None:
            with path("r100").open("rb") as f:
                from hashlib import file_digest

                if file_digest(f, "sha256").hexdigest() != SPEC["r100"]["sha256"]:
                    raise ValueError("R100 weights do not match the calibration model")
            self.encoder = ArcEncoder("r100", self.coreml)
        crop = aligned(image, face)
        return unit(self.encoder(crop))

    def enroll_vector(self, raw, img, row):
        return np.r_[self.descriptor(raw), self.strong(img, row)]

    def enroll_scores(self, x):
        return combine(self.compare(x[:, :513], x[:, :513]), x[:, 513:] @ x[:, 513:].T)

    def rank(self, raw, img, row, gallery):
        fast = self.compare(self.descriptor(raw), gallery[:, :513])[0]
        if not uncertain(fast)[0]:
            return fast, False
        large = gallery[:, 513:] @ self.strong(img, row)
        return combine(fast, large), True
