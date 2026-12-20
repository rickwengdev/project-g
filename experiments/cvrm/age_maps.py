"""Build a local, frozen spatial tap for an age-regression operator comparison."""

import hashlib
from concurrent.futures import ThreadPoolExecutor
from threading import local

import numpy as np

from dataset import DATA, decode, images
from engine import aligned, cv2, primary
from native import NativeEncoder, prepare
from silicon import CloseDetector

state = local()


def one(raw):
    if not hasattr(state, "enc"):
        state.det = CloseDetector()
        state.enc = NativeEncoder()
    img = decode(raw)
    face = primary(state.det(img), img.shape)
    if face is None:
        return np.zeros((8, 8, 32), np.float32), False
    taps = state.enc.forward(prepare(aligned(img, face), 1 / 127.5))
    # A fixed bottleneck shared by all models. Avoid keeping images or large maps on disk.
    feature = taps["448"].reshape(14, 14, 32, 8).mean(-1)
    return cv2.resize(feature, (8, 8), interpolation=cv2.INTER_LINEAR), True


def run():
    with np.load(DATA / "portraits.npz") as source:
        expected = source["hashes"]

    def raw_images():
        for i, (_, _, r) in enumerate(images()):
            if hashlib.sha256(r).hexdigest() != expected[i]:
                raise ValueError("Unexpected AgeDB order")
            yield r

    maps = []
    with ThreadPoolExecutor(3) as pool:
        for i, row in enumerate(pool.map(one, raw_images())):
            maps.append(row)
            if i % 2500 == 0:
                print(i, flush=True)
    if len(maps) != len(expected):
        raise ValueError("Missing AgeDB images")
    x, valid = map(np.asarray, zip(*maps))
    (DATA / "cross").mkdir(exist_ok=True)
    np.savez(DATA / "cross/age.npz", hashes=expected, x=x, valid=valid)
    print("complete", x.shape, int(valid.sum()))


if __name__ == "__main__":
    run()
