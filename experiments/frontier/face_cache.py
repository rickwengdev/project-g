"""Consistent alignment for AgeDB and LFW. All derived features stay local."""

import hashlib
import tarfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from threading import local

from dataset import decode, images, partitions
from engine import DATA, aligned, cv2, np, primary
from native import NativeEncoder, prepare
from portrait import TAPS
from protocol import selected
from silicon import CloseDetector

from .assets import LOCAL


def pairs():
    def file(name, index):
        return name + "_" + f"{int(index):04d}" + ".jpg"

    rows = []
    with (LOCAL / "pairs.txt").open() as src:
        if next(src).split() != ["10", "300"]:
            raise ValueError("Expected LFW View 2 pairs")
        for i, row in enumerate(src):
            fields = row.split()
            same = len(fields) == 3
            if same != (i % 600 < 300) or len(fields) not in (3, 4):
                raise ValueError("Unexpected pair structure")
            rows.append(
                (file(*fields[:2]), file(fields[0] if same else fields[2], fields[-1]), same, i // 600)
            )
    if len(rows) != 6000:
        raise ValueError("Incomplete pairs file")
    return rows


def lfw_images():
    names = sorted({k for a, b, _, _ in pairs() for k in (a, b)})
    found = {}
    with tarfile.open(LOCAL / "lfw.tgz", "r|gz") as stream:
        keep = set(names)
        for f in stream:
            if not f.isfile():
                continue
            name = Path(f.name).name
            if name in keep:
                if name in found:
                    raise ValueError("Duplicate file")
                found[name] = stream.extractfile(f).read()
    if len(found) != len(names):
        raise ValueError("Missing LFW photos")
    return names, [found[n] for n in names]


def crop_face(img, box):
    x, y, w, h = box[:4]
    a, b = max(0, round(x)), max(0, round(y))
    c, d = min(img.shape[1], round(x + w)), min(img.shape[0], round(y + h))
    return img[b:d, a:c]


def taps(encoder, crop):
    t = encoder.forward(prepare(crop, 1 / 127.5))
    v = (encoder.fc @ t["513"].ravel()) * encoder.factor + encoder.offset
    z = np.concatenate([t[key].mean((0, 1)) for key in TAPS])
    spread = np.concatenate([t[key].std((0, 1)) for key in TAPS])
    return v, z, spread


state = local()


def process(item):
    raw, extra = item
    if not hasattr(state, "net"):
        state.det = CloseDetector()
        state.net = NativeEncoder()
    img = decode(raw)
    face = primary(state.det(img), img.shape)
    if face is None:
        return None
    crop = aligned(img, face)
    if extra:
        a, b, s = taps(state.net, crop)
        u, v, r = taps(state.net, cv2.flip(crop, 1))
        return crop, np.r_[a, (a + u) * 0.5, (b + v) * 0.5, (s + r) * 0.5], face[:4]
    v, _z = state.net.encode(crop)
    mv, _ = state.net.encode(cv2.flip(crop, 1))
    return crop, np.r_[v, (v + mv) * 0.5], face[:4]


def atomic_save(file, **items):
    p = LOCAL / file
    tmp = p.with_suffix(".tmp")
    with tmp.open("wb") as f:
        np.savez(f, **items)
    tmp.replace(p)


def build(dataset):
    age = dataset == "age"
    if age:
        with np.load(DATA / "portraits.npz") as f:
            ids, hashes = f["ids"], f["hashes"]
        src = [r for _, _, r in images()]
        if not np.array_equal(hashes, [hashlib.sha256(r).hexdigest() for r in src]):
            raise ValueError("Data drift")
        gallery = selected(ids)
        test = partitions(ids)[-1]
    else:
        _names, src = lfw_images()
        gallery = np.arange(len(src))
    n = len(src)
    valid = np.zeros(n, bool)
    faces = np.zeros((len(gallery), 112, 112, 3), np.uint8)
    features = np.zeros((n, 4096 if age else 1024), "f")
    boxes = np.zeros((n, 4), "f")
    lookup = {idx: j for j, idx in enumerate(gallery)}
    with ThreadPoolExecutor(3) as pool:
        for i, output in enumerate(pool.map(process, ((r, age) for r in src))):
            if output is not None:
                valid[i] = True
                crop, features[i], boxes[i] = output
                if i in lookup:
                    faces[lookup[i]] = crop
            if i % 1500 == 0:
                print(dataset, i, flush=True)
    if age:
        with np.load(DATA / "silicon.npz") as f:
            if not np.array_equal(valid, f["valid"]):
                raise ValueError("Detection drift")
            np.testing.assert_allclose(features[:, 512:1024], f["v"], atol=1e-5, rtol=2e-5)
            np.testing.assert_allclose(features[:, 1024:2560], f["z"], atol=1e-5, rtol=2e-5)
        atomic_save("age_spread.npz", spread=features[:, 2560:], hashes=hashes)
        atomic_save("age_boxes.npz", boxes=boxes[test], ix=test, valid=valid[test])
    atomic_save(
        dataset + "_aligned.npz",
        images=faces,
        ix=gallery,
        valid=valid[gallery],
        raw=features[gallery, :512],
        flip=features[gallery, 512:1024],
    )
    print("complete", dataset, n, int(valid.sum()), flush=True)


if __name__ == "__main__":
    import sys

    for name in sys.argv[1:] or ["age", "lfw"]:
        build(name)
