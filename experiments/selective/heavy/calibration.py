"""Capture response tensors from the same fixed analytic and unlabeled training inputs."""

from __future__ import annotations

import argparse
import gc
import hashlib
import io
import json
import time
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile

import cv2
import numpy as np
import onnxruntime as ort

from experiments.selective import responses
from experiments.selective.common import digest, save
from experiments.single.dataset import names

from . import models as m

COUNT = {"field": 384, "real": 320}
ROOT = m.DATA / "responses"
BUDGET = 1_800_000_000
PARENT = "c71b739753eadc1697ec61a076efd65d3dd5c0244669e792eba1c15c5d78d624"


def result(k, domain):
    if k not in m.KEYS or domain not in COUNT:
        raise ValueError("Unknown calibration set or model")
    return ROOT / f"{k}_{domain}.npz"


def planned(domain):
    if domain == "field":
        return [str(i) for i in range(COUNT[domain])]
    if domain == "real":
        return names("fit")[: COUNT[domain]]
    raise ValueError(domain)


def signatures():
    parent = m.OUT.parent / "freeze.json"
    if digest(parent) != PARENT or responses.COUNT != COUNT:
        raise ValueError("Changed calibration definition")
    lock = json.loads(parent.read_text())
    for f in ("fields", "models", "responses", "cert", "peers", "protocol"):
        name = f"experiments/selective/{f}." + ("json" if f == "protocol" else "py")
        if digest(m.BASE / name) != lock["files"][name]:
            raise ValueError(name)
    return {p.name: digest(p) for p in (Path(__file__), Path(m.__file__))}


def token(k, domain):
    return {
        "parent": PARENT,
        "domain": domain,
        "model": k,
        "model_sha256": digest(m.source(k)),
        "images": COUNT[domain],
        "order_sha256": hashlib.sha256("\n".join(planned(domain)).encode()).hexdigest(),
        "scripts": signatures(),
        "preselection": m.FLOOR,
        "n_columns": m.FEATURES,
    }


def verify(k, domain):
    p = result(k, domain)
    side = p.with_suffix(".ok")
    if not side.exists():
        return False
    rec = json.loads(side.read_text())
    if rec["token"] != token(k, domain) or rec["sha256"] != digest(p):
        raise ValueError("Stale diagnostics")
    return True


def load(k, domain):
    if not verify(k, domain):
        raise ValueError((k, domain, "missing response cache"))
    with np.load(result(k, domain), allow_pickle=False) as archive:
        ids = archive["names"].tolist()
        raw = archive["raw"]
        counts = archive["counts"]
    if (
        ids != planned(domain)
        or counts.shape != (len(ids),)
        or np.any(counts < 0)
        or raw.dtype != np.float32
        or raw.shape != (counts.sum(), m.FEATURES)
        or not np.isfinite(raw).all()
        or np.any(raw[:, 4] <= m.FLOOR)
    ):
        raise ValueError("Corrupt response cache")
    return dict(zip(ids, np.split(raw, counts[:-1].cumsum()), strict=True))


def usage():
    return sum(p.stat().st_size for p in m.DATA.rglob("*") if p.is_file())


def _write(path, ids, rows):
    """Write FP32 arrays losslessly, bounded memory, without a second full concatenation."""
    n = np.asarray(list(map(len, rows)), "<i8")
    temp = path.with_suffix(".partial")
    with ZipFile(temp, "w", compression=ZIP_DEFLATED, compresslevel=2) as pack:
        for key, array in (("names", np.asarray(ids)), ("counts", n)):
            buf = io.BytesIO()
            np.save(buf, array, allow_pickle=False)
            pack.writestr(key + ".npy", buf.getvalue())
        with pack.open("raw.npy", "w", force_zip64=True) as stream:
            header = {
                "descr": "<f4",
                "fortran_order": False,
                "shape": (int(n.sum()), m.FEATURES),
            }
            np.lib.format.write_array_header_1_0(stream, header)
            for block in rows:
                if usage() + block.nbytes + 4_000_000 > BUDGET:
                    raise RuntimeError("Heavy storage limit reached")
                stream.write(np.ascontiguousarray(block, dtype="<f4").tobytes())
    temp.replace(path)


def capture_set(k, domain, net):
    identity = token(k, domain)
    t = time.monotonic()
    ids = []
    raw = []
    h = hashlib.sha256()
    for name, im in responses.images(domain):
        ids.append(name)
        x = net(im)
        if (
            x.dtype != np.float32
            or x.shape[1] != m.FEATURES
            or not np.isfinite(x).all()
        ):
            raise ValueError(k)
        h.update(np.asarray(im.shape, dtype="<i8").tobytes())
        h.update(np.ascontiguousarray(im).tobytes())
        raw.append(x)
        if len(ids) % 64 == 0:
            print(
                k,
                domain,
                len(ids),
                sum(map(len, raw)),
                round(time.monotonic() - t, 2),
                flush=True,
            )
    if ids != planned(domain):
        raise ValueError("Changed input panel")
    p = result(k, domain)
    _write(p, ids, raw)
    n = sum(map(len, raw))
    with np.load(p, allow_pickle=False) as data:
        check = np.split(data["raw"], data["counts"][:-1].cumsum())
        if data["names"].tolist() != ids or any(
            not np.array_equal(a, b) for a, b in zip(raw, check, strict=True)
        ):
            raise ValueError("Lossless storage verification failed")
    rec = {
        "token": identity,
        "input_bgr_sha256": h.hexdigest(),
        "sha256": digest(p),
        "bytes": p.stat().st_size,
        "rows": n,
        "runtime": net.metadata,
        "runtime_version": ort.__version__,
        "storage": "NPZ float32 lossless, photo and label free",
    }
    save(p.with_suffix(".ok"), rec)
    save(m.OUT / "responses" / (p.stem + ".json"), rec)
    print(
        k, domain, "complete", n, p.stat().st_size, "total bytes", usage(), flush=True
    )


def run(keys):
    ROOT.mkdir(parents=True, exist_ok=True)
    cv2.setNumThreads(1)
    for key in keys:
        if key not in m.KEYS:
            raise ValueError(key)
        for platform in ("cpu", "coreml"):
            rec = json.loads((m.OUT / f"verify_{platform}.json").read_text())
            if (
                rec["source_sha256"] != digest(Path(m.__file__))
                or rec["models"][key]["source"]["sha256"] != m.SHA[key]
            ):
                raise ValueError("Run synthetic parity before capture")
        need = [domain for domain in COUNT if not verify(key, domain)]
        if not need:
            continue
        net = m.capture(key, coreml=True)
        for domain in need:
            capture_set(key, domain, net)
            gc.collect()
        del net
        gc.collect()


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--keys", nargs="+", choices=m.KEYS, default=m.KEYS)
    run(p.parse_args().keys)
