"""Build the new paired-view cache without changing any baseline features."""

import hashlib
from concurrent.futures import ThreadPoolExecutor
from threading import local

from dataset import decode, images
from engine import DATA, np, primary
from silicon import CloseDetector, SymmetricEncoder

cache = local()


def one(raw):
    if not hasattr(cache, "det"):
        cache.det = CloseDetector()
        cache.enc = SymmetricEncoder()
    im = decode(raw)
    face = primary(cache.det(im), im.shape)
    if face is None:
        return np.zeros(512, np.float32), np.zeros(1536, np.float32), False
    v, z = cache.enc(im, face)
    return v, z, True


def collect():
    with np.load(DATA / "portraits.npz") as f:
        expected = f["hashes"]

    def raws():
        for i, (_, _, raw) in enumerate(images()):
            if hashlib.sha256(raw).hexdigest() != expected[i]:
                raise ValueError("AgeDB input order changed")
            yield raw

    rows = []
    with ThreadPoolExecutor(3) as pool:
        for i, triple in enumerate(pool.map(one, raws())):
            rows.append(triple)
            if i % 2000 == 0:
                print(i, flush=True)
    if len(rows) != len(expected):
        raise ValueError("AgeDB cache incomplete")
    v, z, valid = map(np.asarray, zip(*rows))
    np.savez(DATA / "silicon.npz", hashes=expected, v=v, z=z, valid=valid)


if __name__ == "__main__":
    collect()
