"""Small supervised heads, with no dependency on scikit-learn at inference."""

import hashlib

from engine import MODELS, np, unit


def representation(raw, center, projection, q_mean, q_std):
    adapted = unit((unit(raw) - center) @ projection)
    quality = (np.linalg.norm(raw, axis=-1) - q_mean) / q_std
    return np.concatenate([adapted, np.clip(quality, -3, 3)[..., None]], axis=-1)


def centroid(samples):
    mean = samples.mean(axis=0)
    mean[:512] = unit(mean[:512])
    return mean


def pair_features(sim, a, b):
    low, high = np.minimum(a, b), np.maximum(a, b)
    return np.stack((sim, low, high, sim * low, sim * high), axis=-1)


def scores(probes, gallery, weights):
    probes = np.atleast_2d(probes)
    base = probes[:, :512] @ gallery[:, :512].T
    features = pair_features(base, probes[:, 512, None], gallery[None, :, 512])
    return features @ weights


def age_features(v, z, original):
    return np.concatenate((unit(v), np.log1p(z), np.asarray(original)[..., None]), axis=-1)


class Heads:
    def __init__(self, path=MODELS / "project_g.npz"):
        self.version = hashlib.sha256(path.read_bytes()).hexdigest()
        with np.load(path, allow_pickle=False) as file:
            self.params = dict(file)
        self.threshold = float(self.params["threshold"])
        self.radius = float(self.params["radius"])

    def descriptor(self, raw):
        p = self.params
        return representation(raw, p["center"], p["projection"], p["q_mean"], p["q_std"])

    def compare(self, probes, gallery):
        return scores(probes, gallery, self.params["pair_weights"])

    def estimate(self, v, z, original):
        x = age_features(v, z, original)
        return np.clip(x @ self.params["age_weights"] + self.params["age_bias"], 0, 110)


class DeepAge:
    """NumPy inference for the optional residual MLP."""
    def __init__(self):
        with np.load(MODELS / "deep_age.npz") as f:
            self.params = dict(f)
        self.radius = float(self.params["radius"])

    def estimate(self, v, z, original):
        p = self.params
        x = (age_features(v, z, original).astype("f") - p["mu"]) / p["std"]
        for layer in ("0", "3", "5"):
            x = x @ p[layer + ".weight"].T + p[layer + ".bias"]
            if layer != "5":
                x = np.maximum(0, x)
        return np.clip(original + x[..., 0], 0, 110)
