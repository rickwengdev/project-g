"""Local portrait features, perceptual duplicate keys and train-only paired views."""

import hashlib
from concurrent.futures import ThreadPoolExecutor
from threading import local

from dataset import decode, images, partitions
from engine import DATA, aligned, cv2, np, primary
from portrait import TAPS, PortraitEncoder, portrait_detector

cache = local()


def extract_one(item):
    raw, training = item
    if not hasattr(cache, "encoder"):
        cache.encoder, cache.detector = PortraitEncoder(), portrait_detector()
    im = decode(raw)
    gray = cv2.cvtColor(im, cv2.COLOR_BGR2GRAY)
    low = cv2.resize(gray, (9, 8), interpolation=cv2.INTER_AREA)
    dhash = np.packbits(low[:, 1:] > low[:, :-1])
    face = primary(cache.detector(im), im.shape)
    if face is None:
        return dhash, None
    crop = aligned(im, face)
    v, z = cache.encoder.encode(crop)
    second = cache.encoder.encode(cv2.flip(crop, 1)) if training else None
    return dhash, (v, z, face[-1], second)


def prepare():
    src = list(images())
    ids = np.array([p for p, _, _ in src])
    ages = np.array([a for _, a, _ in src])
    hashes = np.array([hashlib.sha256(r).hexdigest() for _, _, r in src])
    tr = partitions(ids)[0]
    n = len(src)
    v = np.zeros((n, 512), np.float32)
    z = np.zeros((n, sum(TAPS.values())), np.float32)
    score = np.zeros(n, np.float32)
    keys = np.zeros((n, 8), np.uint8)
    flip_v, flip_z = np.zeros_like(v[tr]), np.zeros_like(z[tr])
    lookup = dict(zip(tr, range(len(tr))))
    with ThreadPoolExecutor(max_workers=3) as pool:
        work = ((r, i in lookup) for i, (_, _, r) in enumerate(src))
        for i, (key, row) in enumerate(pool.map(extract_one, work)):
            keys[i] = key
            if row is not None:
                v[i], z[i], score[i], second = row
                if second is not None:
                    flip_v[lookup[i]], flip_z[lookup[i]] = second
            if i % 1500 == 0:
                print(i, flush=True)
    np.savez(
        DATA / "portraits.npz",
        ids=ids,
        ages=ages,
        hashes=hashes,
        v=v,
        z=z,
        score=score,
        dhash=keys,
        flip_v=flip_v,
        flip_z=flip_z,
        train_rows=tr,
    )
    print("complete", len(ids))


if __name__ == "__main__":
    prepare()
