"""Bounded Colab worker. One FP32 pass per public image and physical graph."""

from __future__ import annotations

import os

# Must precede CUDA initialization, including any optional PyTorch imports.
os.environ["NVIDIA_TF32_OVERRIDE"] = "0"
os.environ["OMP_NUM_THREADS"] = "1"

import argparse
import gc
import hashlib
import json
import platform
import tempfile
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from zipfile import ZipFile

import cv2
import numpy as np
import onnx
import onnxruntime as ort
import scipy

if __package__:
    from . import pg_metrics as metrics
    from . import pg_models as models
else:
    import pg_metrics as metrics
    import pg_models as models

START = time.monotonic()


class TimeBudget(RuntimeError):
    """Soft deadline. Completed model pairs remain portable."""


def canonical(obj):
    return json.dumps(
        obj, sort_keys=True, separators=(",", ":"), allow_nan=False
    ).encode()


def emit(stage, **extra):
    print(
        json.dumps(
            {"stage": stage, "seconds": round(time.monotonic() - START, 2), **extra},
            allow_nan=False,
        ),
        flush=True,
    )


def check_time(deadline, margin=0):
    if time.monotonic() + margin >= deadline:
        raise TimeBudget("Soft time budget reached")


def gpu_info(protocol):
    import torch

    ort.preload_dlls()
    if (
        not torch.cuda.is_available()
        or "CUDAExecutionProvider" not in ort.get_available_providers()
    ):
        raise RuntimeError("CUDA provider unavailable")
    device = torch.cuda.get_device_name(0)
    if device != protocol["gpu"]:
        raise RuntimeError("Expected NVIDIA L4")
    if sorted(
        ["onnx==" + onnx.__version__, "onnxruntime-gpu==" + ort.__version__]
    ) != sorted(protocol["packages"]):
        raise RuntimeError("Unpinned ORT or ONNX")
    return torch, {
        "gpu": device,
        "torch": str(torch.__version__),
        "cuda": torch.version.cuda,
        "cudnn": torch.backends.cudnn.version(),
        "providers": ort.get_available_providers(),
        "preprocessing": cv2.__version__,
        "numpy": np.__version__,
        "onnx": onnx.__version__,
        "ort": ort.__version__,
        "scipy": scipy.__version__,
        "python": platform.python_version(),
        "tf32_override": os.environ["NVIDIA_TF32_OVERRIDE"],
    }


def session(graph, cuda):
    opts = ort.SessionOptions()
    opts.intra_op_num_threads = opts.inter_op_num_threads = 1
    opts.use_deterministic_compute = True
    opts.log_severity_level = 3
    providers = ["CPUExecutionProvider"]
    if cuda:
        providers.insert(
            0,
            (
                "CUDAExecutionProvider",
                {
                    "device_id": "0",
                    "cudnn_conv_algo_search": "HEURISTIC",
                    "use_tf32": "0",
                    "do_copy_in_default_stream": "1",
                    "arena_extend_strategy": "kSameAsRequested",
                },
            ),
        )
    net = ort.InferenceSession(graph, opts, providers=providers)
    net.disable_fallback()
    name = net.get_providers()[0]
    if name != ("CUDAExecutionProvider" if cuda else "CPUExecutionProvider"):
        raise RuntimeError("Unexpected execution provider")
    if len(net.get_inputs()) != 1 or any(
        x.type != "tensor(float)" for x in net.get_inputs() + net.get_outputs()
    ):
        raise RuntimeError("Expected float32 inference")
    options = net.get_provider_options()[name]
    if cuda and (
        str(options.get("use_tf32", "")).lower() not in {"0", "false"}
        or os.environ.get("NVIDIA_TF32_OVERRIDE") != "0"
    ):
        raise RuntimeError("TF32 disablement not confirmed by provider")
    return net, {
        "provider": name,
        "tf32": False,
        "batch": 1,
        "input_dtype": "float32",
        "use_tf32_option": options.get("use_tf32"),
        "deterministic_compute": True,
        "convolution_search": options.get("cudnn_conv_algo_search"),
    }


def load_images(keys, archive, folder, deadline):
    """A shared uint8 mmap avoids JPEG work for the 84 exported graphs."""
    cache = np.memmap(
        folder / "centered.u8", mode="w+", dtype="u1", shape=(len(keys), 640, 640, 3)
    )
    scales = [None] * len(keys)
    with ZipFile(archive) as z:
        names = ["WIDER_val/images/" + k for k in keys]
        if not set(names) <= set(z.namelist()):
            raise ValueError("Missing public validation images")

        def read(i):
            data = z.read(names[i])
            a = cv2.imdecode(np.frombuffer(data, "u1"), cv2.IMREAD_COLOR)
            cache[i], scales[i] = models.center(a)

        with ThreadPoolExecutor(3) as pool:
            for first in range(0, len(keys), 96):
                check_time(deadline, 20)
                list(pool.map(read, range(first, min(first + 96, len(keys)))))
    cache.flush()
    return cache, scales


class Frames:
    """One normalized input stream per preprocessing family, never per arm.

    L4 cache uses about 14.77 GiB at 3,226 images. A low-memory mode streams
    the same OpenCV blobs from the shared uint8 source, still batch one.
    """

    def __init__(
        self, cache, scales, mode, torch=None, device_cache=True, deadline=float("inf")
    ):
        self.cache = cache
        self.scales = scales
        self.mode = mode
        self.gpu = None
        self.stride = 3 * 640 * 640 * 4
        if torch is not None and device_cache:
            torch.cuda.empty_cache()
            free, _ = torch.cuda.mem_get_info()
            if free > len(scales) * self.stride + 5_500_000_000:
                try:
                    self.gpu = torch.empty(
                        (len(scales), 3, 640, 640), dtype=torch.float32, device="cuda:0"
                    )
                except torch.cuda.OutOfMemoryError:
                    self.gpu = None
        # Only one normalization pass for GPU cache; hash every FP32 input tensor.
        h = hashlib.sha256()
        for i in range(len(scales)):
            if i % 64 == 0:
                check_time(deadline, 15)
            a = self.host(i)
            if (
                a.shape != (1, 3, 640, 640)
                or a.dtype != np.float32
                or not a.flags.c_contiguous
            ):
                raise ValueError("Unexpected input tensor")
            h.update(memoryview(a))
            if self.gpu is not None:
                self.gpu[i].copy_(torch.from_numpy(a[0]))
        if self.gpu is not None:
            torch.cuda.synchronize()
        self.fingerprint = h.hexdigest()

    def host(self, i):
        return models.blob(self.cache[i], self.mode, self.scales[i])

    def bind(self, io_binding, key, i):
        if self.gpu is None:
            io_binding.bind_cpu_input(key, self.host(i))
        else:
            io_binding.bind_input(
                key,
                "cuda",
                0,
                np.float32,
                (1, 3, 640, 640),
                self.gpu.data_ptr() + i * self.stride,
            )


def collect(graph, entry, frames, nms, *, cuda, deadline=float("inf")):
    """Double-buffer CPU outputs. The first true image discovers output shapes."""
    net, provider = session(graph, cuda)
    key = net.get_inputs()[0].name
    names = [v.name for v in net.get_outputs()]
    first = net.run(None, {key: frames.host(0)})

    def finish(out, i):
        raw = models.decode(entry, out, frames.scales[i])
        return nms(raw).copy(), len(raw)

    rows = [finish(first, 0)]
    pairs = []
    for _ in range(2):
        outputs = [np.empty_like(a) for a in first]
        binding = net.io_binding()
        for name, arr in zip(names, outputs, strict=True):
            binding.bind_output(name, "cpu", 0, arr.dtype, arr.shape, arr.ctypes.data)
        pairs.append((binding, outputs))
    last = None
    with ThreadPoolExecutor(1) as pool:
        for i in range(1, len(frames.scales)):
            if i % 64 == 0:
                check_time(deadline, 5)
            binding, outputs = pairs[i % 2]
            frames.bind(binding, key, i)
            net.run_with_iobinding(binding)
            # Previous output is owned by the other buffer until this wait.
            if last is not None:
                rows.append(last.result())
            last = pool.submit(finish, outputs, i)
        if last is not None:
            rows.append(last.result())
    if len(rows) != len(frames.scales):
        raise ValueError("Incomplete pass")
    detections, before = zip(*rows, strict=True)
    return detections, before, provider


def graph_result(
    entry, arm, base, read, frames, nms, targets, counts, boxes, deadline, cuda
):
    t = time.monotonic()
    graph = models.physical(entry, arm, base, read)
    rows, pre, provider = collect(
        graph, entry, frames, nms, cuda=cuda, deadline=deadline
    )
    data, trace = metrics.evidence(rows, targets, pre, boxes)
    summary = metrics.summarize(data, counts)
    packed = metrics.pack(data)
    result = {
        "sha256": models.sha(graph),
        "physical": True,
        "inferences": len(rows),
        "evidence": entry["key"] + "_" + arm + ".npz",
        "evidence_sha256": models.sha(packed),
        "prediction_sha256": trace,
        "input_sha256": frames.fingerprint,
        "summary": summary,
        "execution": provider,
        "worker_seconds": round(time.monotonic() - t, 3),
    }
    return result, packed


def run_pair(entry, source, read, frames, nms, targets, counts, boxes, deadline, cuda):
    if frames.mode != entry["mode"]:
        raise ValueError("Preprocessing mismatch")
    base = models.recover(entry, source, read)
    evidence = {}
    item = {
        "key": entry["key"],
        "family": entry["family"],
        "input_sha256": frames.fingerprint,
        "device_cache": frames.gpu is not None,
        "arms": {},
    }
    for arm in ("base", *models.METHODS):
        spec = entry[arm]
        if arm != "base" and spec["abstain"]:
            if spec["sha256"] != entry["base"]["sha256"] or spec["changes"]:
                raise ValueError("Refusal did not preserve exact base")
            item["arms"][arm] = {
                "sha256": spec["sha256"],
                "physical": False,
                "inferences": 0,
                "same_as": "base",
            }
            continue
        check_time(deadline, 10)
        result, b = graph_result(
            entry, arm, base, read, frames, nms, targets, counts, boxes, deadline, cuda
        )
        evidence[result["evidence"]] = b
        item["arms"][arm] = result
        emit(
            "physical",
            key=entry["key"],
            arm=arm,
            ap=result["summary"]["AP50"],
            images=result["inferences"],
            elapsed=result["worker_seconds"],
        )
    return item, evidence


def checkpoint(path, report, artifacts):
    """ZIP_STORED of already compressed NPZs. A crash leaves the last whole pair intact."""
    temp = path.with_suffix(".partial")
    with ZipFile(temp, "w") as z:
        for name, v in artifacts.items():
            z.writestr(name, v)
        z.writestr("receipt.json", canonical(report))
    temp.replace(path)


def validate_spec(spec, read):
    protocol = spec["protocol"]
    if models.sha(canonical(protocol)) != spec["protocol_sha256"]:
        raise ValueError("Protocol hash")
    if (
        not spec["order"]
        or set(spec["order"]) != set(spec["models"])
        or len(spec["order"]) != len(spec["models"])
    ):
        raise ValueError("Model ordering")
    for name, expected in protocol["artifacts"].items():
        if Path(name).name != name or models.sha(read(name)) != expected:
            raise ValueError("Drifted worker file " + name)
    for key, entry in spec["models"].items():
        if key != entry["key"] or not key.isalnum():
            raise ValueError("Invalid key")
        for a in models.active(entry)[1:]:
            patch = entry[a]["patch"]
            if (
                Path(patch).name != patch
                or models.sha(read(patch)) != entry[a]["patch_sha256"]
            ):
                raise ValueError("Invalid update")


def _run(spec, work, report, artifacts, out, read, args):
    from local_wider import annotations

    protocol = spec["protocol"]
    deadline = START + args.seconds
    torch, meta = gpu_info(protocol)
    report["backend"] = meta
    emit("gpu", name=meta["gpu"], ort=meta["ort"])
    cv2.setNumThreads(1)
    nms = models.Suppression(Path("nms.cpp"), work)
    gt = annotations()
    keys = list(gt)
    targets = list(gt.values())
    counts = np.stack([mask.sum(0) for _, mask in targets]).astype("<u2")
    if (
        len(keys) != protocol["images"]
        or counts.sum(0).tolist() != protocol["annotation_totals"]
    ):
        raise ValueError("WIDER coverage")
    reference = metrics.pack({"names": np.asarray(keys), "totals": counts})
    artifacts["reference.npz"] = reference
    report.update(
        order_sha256=metrics.key_hash(keys), reference_sha256=models.sha(reference)
    )
    shared = {}
    with ThreadPoolExecutor(3) as pool:
        download = pool.submit(
            models.download, protocol["public_val"], work / "val.zip"
        )
        for key in spec["order"]:
            src = spec["models"][key]["source"]
            if src["sha256"] not in shared:
                shared[src["sha256"]] = pool.submit(models.acquire, src, work)
        cache, scales = load_images(keys, download.result(), work, deadline)
        emit("prepared", images=len(keys))
        mode = None
        frames = None
        for key in spec["order"]:
            check_time(deadline, 30)
            entry = spec["models"][key]
            try:
                source = shared[entry["source"]["sha256"]].result()
                if entry["mode"] != mode:
                    mode = None
                    frames = None
                    gc.collect()
                    frames = Frames(
                        cache, scales, entry["mode"], torch, not args.stream, deadline
                    )
                    mode = entry["mode"]
                    emit(
                        "inputs",
                        mode=mode,
                        device_cache=frames.gpu is not None,
                        sha=frames.fingerprint,
                    )
                item, payload = run_pair(
                    entry,
                    source,
                    read,
                    frames,
                    nms,
                    targets,
                    counts,
                    spec["boxes"],
                    deadline,
                    True,
                )
                report["completed"][key] = item
                artifacts.update(payload)
                emit("complete_model", key=key, count=len(report["completed"]))
            except TimeBudget:
                raise
            except Exception as e:  # noqa: BLE001 -- preserve all native ORT failure classes in receipt
                # Fail closed on each pair. Other independent public checks can finish.
                report["failed"][key] = {
                    "kind": type(e).__name__,
                    "message": str(e)[:350],
                }
                emit("failed", key=key, reason=report["failed"][key])
            checkpoint(out, report, artifacts)
            gc.collect()


def run(args):
    path = Path("public.json")
    spec = json.loads(path.read_text())
    report = {
        "protocol_sha256": spec["protocol_sha256"],
        "manifest_sha256": models.digest(path),
        "requested": spec["order"],
        "boxes": spec["boxes"],
        "status": "partial",
        "completed": {},
        "failed": {},
    }
    artifacts = {}
    out = Path("results.zip")
    checkpoint(out, report, artifacts)

    def read(k):
        if Path(k).name != k:
            raise ValueError("Invalid job entry")
        return Path(k).read_bytes()

    try:
        validate_spec(spec, read)
        with tempfile.TemporaryDirectory(dir=".") as d:
            _run(spec, Path(d), report, artifacts, out, read, args)
        if len(report["completed"]) == len(spec["order"]):
            report["status"] = "complete"
    except TimeBudget:
        report["status"] = "deadline"
    except BaseException as e:
        report["status"] = "failed"
        report["error"] = {"kind": type(e).__name__, "message": str(e)[:350]}
        raise
    finally:
        checkpoint(out, report, artifacts)
        emit(
            "end",
            status=report["status"],
            complete=len(report["completed"]),
            failed=list(report["failed"]),
        )
    if report["failed"]:
        raise RuntimeError(
            "Some model groups failed. Inspect results.zip and resume only missing groups."
        )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--seconds", type=int, default=3550)
    p.add_argument("--stream", action="store_true")
    run(p.parse_args())
