"""Local training and measurement helpers. Only the existing fit and dev panels are allowed."""

from pathlib import Path
from zipfile import ZipFile

from dataset import decode
from engine import cv2, letterbox
from experiments.direction import rivals
from experiments.frontier.runtime import Session
from experiments.robust.data import sources

PROJECT = Path(__file__).resolve().parents[3]
ROOT = PROJECT / "data/budget/yolo"
OUT = PROJECT / "reports/budget/yolo"
ORIG = rivals.file("yolo5m")
PANELS = ("wider", "ufdd")


def images(domain, part, limit=None):
    if part not in ("fit", "dev") or domain not in PANELS:
        raise ValueError("Development images only")
    path, members = sources(domain, part)
    with ZipFile(path) as z:
        for k in list(members)[:limit]:
            yield k, decode(z.read(members[k]))


def prepare(image):
    canvas, r, x, y = letterbox(image, 640, 114)
    return cv2.dnn.blobFromImage(canvas, 1 / 255, swapRB=True), (r, x, y)


def detector(path, coreml=True):
    net = rivals.Rival.__new__(rivals.Rival)
    net.net = Session("yolo5m", 640, coreml, file=path)
    return net
