"""Exercise the real frame loop on moving two-person composites without a camera."""

import json
import tempfile
import time
from pathlib import Path
from unittest.mock import patch

from app import Pipeline, live
from dataset import decode, images
from engine import REPORTS, cv2, np
from model import centroid
from protocol import trials
from train_silicon import load_cache


class Replay:
    def __init__(self, frames):
        self.frames = frames
        self.count = 0
        self.closed = False

    def isOpened(self):
        return True

    def read(self):
        frame = self.frames[self.count]
        self.count += 1
        return True, frame

    def key(self, _):
        return 27 if self.count == len(self.frames) else -1

    def release(self):
        self.closed = True


def frames(left, right):
    for k in range(26):
        frame = np.full((720, 1280, 3), 100, np.uint8)
        for j, img in enumerate([left, right]):
            x = 78 + 610 * j + int(np.sin(k * 0.38 + j) * 36)
            y = 105 + int(np.cos(k * 0.25 + j) * 34)
            frame[y : y + 490, x : x + 490] = cv2.resize(img, (490, 490))
        yield frame


def simulate(pipe, inputs, expected):
    stream = Replay(inputs)
    results = []
    original = pipe.analyze

    def observe(img):
        rows = original(img)
        ordered = sorted(rows, key=lambda r: r["box_xyxy"][0])
        results.append([(r["name"], r["status"], r["estimated_age"] is not None) for r in ordered])
        return rows

    with (
        patch.object(cv2, "VideoCapture", return_value=stream),
        patch.object(cv2, "imshow", return_value=None),
        patch.object(cv2, "waitKey", side_effect=stream.key),
        patch.object(cv2, "getWindowProperty", return_value=1),
        patch.object(cv2, "destroyAllWindows", return_value=None),
        patch.object(pipe, "analyze", observe),
    ):
        start = time.perf_counter()
        live(pipe, 0)
        elapsed = time.perf_counter() - start
    if not stream.closed or stream.count != len(inputs):
        raise RuntimeError("Replay did not complete")
    return {
        "frames": len(inputs),
        "correct_frames": sum(r == expected for r in results),
        "loop_fps": len(inputs) / elapsed,
    }


def run():
    ids, _, v, _, _ = load_cache()
    e, q, labels = list(trials(ids))[1]
    probes = [q[labels == j][0] for j in (0, 1, -1)]
    photos = {i: decode(r) for i, (_, _, r) in enumerate(images()) if i in probes}
    left, right, unknown = [photos[i] for i in probes]
    report = {}
    with tempfile.TemporaryDirectory() as tmp:
        for crowd in (False, True):
            pipe = Pipeline(Path(tmp) / "temp.npz", native=True, crowd=crowd)
            pipe.db = {
                name: centroid(pipe.heads.descriptor(v[rows])) for name, rows in zip(["A", "B"], e[:2])
            }
            known = ("A", "matched", True)
            a = simulate(pipe, list(frames(left, right)), [known, ("B", "matched", True)])
            b = simulate(pipe, list(frames(left, unknown)), [known, (None, "unknown", True)])
            report["crowd" if crowd else "close"] = {"two_known": a, "known_unknown": b}
    (REPORTS / "native_replay.json").write_text(json.dumps(report, indent=2) + "\n")
    print(report)


if __name__ == "__main__":
    run()
