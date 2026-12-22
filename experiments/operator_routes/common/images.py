"""COCO photos as unlabelled natural images, read straight from the archive."""

import hashlib
import io
import zipfile
from pathlib import Path

import numpy as np
import torch
from PIL import Image

ROOT = Path(__file__).resolve().parents[3]
ARCHIVE = ROOT / "data/paired_coco/images.zip"
CACHE = ROOT / "data/operator_routes/common"
MEAN = np.array([0.485, 0.456, 0.406], "f")
STD = np.array([0.229, 0.224, 0.225], "f")


def names(salt="operator-routes-v1"):
    """All photo names in a fixed pseudo-random order that does not depend on content."""
    with zipfile.ZipFile(ARCHIVE) as z:
        found = [n for n in z.namelist() if n.endswith(".jpg")]
    return sorted(found, key=lambda n: hashlib.sha256(f"{salt}|{Path(n).stem}".encode()).digest())


def photo(data, resize=232, crop=224):
    im = Image.open(io.BytesIO(data)).convert("RGB")
    w, h = im.size
    s = resize / min(w, h)
    im = im.resize((round(w * s), round(h * s)), Image.BILINEAR)
    a, b = (im.width - crop) // 2, (im.height - crop) // 2
    return np.asarray(im.crop((a, b, a + crop, b + crop)))


def pixels(count=5000):
    """uint8 array (count, 224, 224, 3), cached on disk in the fixed order."""
    CACHE.mkdir(parents=True, exist_ok=True)
    path = CACHE / f"coco224_{count}.npy"
    if not path.exists():
        with zipfile.ZipFile(ARCHIVE) as z:
            data = np.stack([photo(z.read(n)) for n in names()[:count]])
        np.save(path, data)
    return np.load(path, mmap_mode="r")


def tensor(batch):
    x = (np.asarray(batch, "f") / 255 - MEAN) / STD
    return torch.from_numpy(x.transpose(0, 3, 1, 2).copy())
