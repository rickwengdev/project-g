"""Remote public-image inference only. This packet never imports training or test labels."""

from __future__ import annotations

import gc
import hashlib
import json
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from io import BytesIO
from pathlib import Path
from time import monotonic
from zipfile import ZIP_DEFLATED, ZipFile

if __package__:
    from ..public import pg_models as sources
    from ..public import pg_worker as backend
    from . import views
else:
    import pg_models as sources
    import pg_worker as backend
    import views

import cv2
import numpy as np

START = monotonic()
cv2.setNumThreads(1)


def emit(phase, **kw):
    print(
        json.dumps(
            {"phase": phase, "elapsed": round(monotonic() - START, 2), **kw},
            allow_nan=False,
        ),
        flush=True,
    )


def decode(data):
    a = cv2.imdecode(np.frombuffer(data, dtype="u1"), cv2.IMREAD_COLOR)
    if a is None:
        raise ValueError("Unknown image")
    return a


def original(files, root):
    return {s: sources.download(meta, root / (s + ".zip")) for s, meta in files.items()}


def image_cache(dataset, items, files, root):
    """Temporary decoded frames in a file-backed array. No images in the result."""
    views0 = []
    offset = 0
    with ThreadPoolExecutor(4) as pool, (root / "frames.dat").open("wb") as buf:
        for part, keys in items.items():
            src = dataset[part]
            with ZipFile(files[src]) as z:
                for i in range(0, len(keys), 32):
                    futures = [
                        pool.submit(decode, z.read(f"WIDER_{src}/images/" + name))
                        for name in keys[i : i + 32]
                    ]
                    for fut in futures:
                        im = fut.result()
                        views0.append((offset, im.shape))
                        buf.write(im)
                        offset += im.nbytes
                    if i % 1024 == 0:
                        emit("read", split=part, image=i)
    data = np.memmap(root / "frames.dat", dtype="u1", mode="r")
    return [
        data[idx : idx + int(np.prod(shape))].reshape(shape) for idx, shape in views0
    ]


def prefetched(pool, imgs, ids, k, edge, flip):
    futures = deque()
    for i in ids:
        futures.append(pool.submit(views.prepare, imgs[i], k, edge, flip))
        if len(futures) >= 3:
            yield futures.popleft().result()
    while futures:
        yield futures.popleft().result()


def execute(net, nms, k, edge, flip, imgs, ids, deadline):
    key = net.get_inputs()[0].name
    items = []
    t = monotonic()
    with ThreadPoolExecutor(2) as pool:
        for x, geom, crop in prefetched(pool, imgs, ids, k, edge, flip):
            out = net.run(None, {key: x})
            z = views.infer(out, k, edge, geom, crop, flip, nms, extended=True)
            items.append(z)
            if len(items) % 128 == 0 and monotonic() > deadline:
                break
    if not items:
        raise RuntimeError("Empty view")
    raw = np.concatenate(items)
    stream = BytesIO()
    np.savez(stream, x=raw, n=np.array(list(map(len, items)), np.int32))
    return stream.getvalue(), len(items), len(raw), monotonic() - t


def checkpoint(out, report):
    path = Path("result.tmp")
    path.write_text(json.dumps(report, allow_nan=False, indent=2) + "\n")
    path.replace("result.json")
    # Zipfile.close writes a complete central directory before each checkpoint.
    emit("save", chunks=len(report["chunks"]), bytes=out.stat().st_size)


def run():
    cfg = json.loads(Path("bank.json").read_text())
    deadline = START + cfg["seconds"]
    root = Path(".")
    out = root / "bank.zip"
    torch, provider = backend.gpu_info(
        {"gpu": "NVIDIA L4", "packages": cfg["packages"]}
    )
    emit("ready", device=provider["gpu"], version=provider["ort"])
    report = {
        "backend": provider,
        "cfg_sha256": sources.digest("bank.json"),
        "chunks": [],
        "models": {},
    }
    nms = sources.Suppression(Path("nms.cpp"), root)
    files = original(cfg["files"], root)
    frames = image_cache(cfg["dataset"], cfg["keys"], files, root)
    shape = np.array([x.shape[1::-1] for x in frames], np.int32)
    if len(frames) != sum(map(len, cfg["keys"].values())):
        raise ValueError("Frame inventory")
    with ZipFile(out, "w", compression=ZIP_DEFLATED, compresslevel=1) as z:
        f = BytesIO()
        np.save(f, shape)
        z.writestr("wh.npy", f.getvalue())
    checkpoint(out, report)
    current = None
    net = None
    for entry in cfg["jobs"]:
        k, edge, flip, begin, end = entry
        if monotonic() > deadline - 12:
            break
        if current != (k, edge):
            net = None
            gc.collect()
            torch.cuda.empty_cache()
            original_file = sources.acquire(cfg["sources"][k], root)
            raw, meta = views.model_graph(
                k, original_file.read_bytes(), edge, cfg["sources"][k]["sha256"]
            )
            emit("model", model=k, size=edge)
            net, opts = backend.session(raw, True)
            del raw
            report["models"][k + "_" + str(edge)] = {**meta, **opts}
            current = (k, edge)
        for start in range(begin, end, 512):
            if monotonic() > deadline - 8:
                break
            ids = range(start, min(start + 512, end))
            blob, n, count, seconds = execute(
                net, nms, k, edge, flip, frames, ids, deadline
            )
            name = f"{k}_{edge}_{int(flip)}_{start}.npz"
            with ZipFile(out, "a", compression=ZIP_DEFLATED, compresslevel=1) as z:
                z.writestr(name, blob)
            report["chunks"].append(
                {
                    "name": name,
                    "sha256": hashlib.sha256(blob).hexdigest(),
                    "key": k,
                    "edge": edge,
                    "flip": flip,
                    "first": start,
                    "stop": start + n,
                    "detections": count,
                    "seconds": seconds,
                }
            )
            emit(
                "chunk",
                model=k,
                edge=edge,
                flip=flip,
                first=start,
                stop=start + n,
                seconds=round(seconds, 2),
                rows=count,
            )
            checkpoint(out, report)
    emit("done", chunks=len(report["chunks"]))


if __name__ == "__main__":
    run()
