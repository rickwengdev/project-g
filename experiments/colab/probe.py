"""No credentials or mounted storage required. Test the current runtime only."""

import importlib.util
import json
import shutil
import time
import urllib.request

import torch


def probe():
    if not torch.cuda.is_available():
        raise RuntimeError("Expected a CUDA runtime")
    device = torch.cuda.get_device_properties(0)
    info = {
        "gpu": device.name,
        "torch": str(torch.__version__),
        "vram_gib": round(device.total_memory / 2**30, 1),
        "disk_gib": round(shutil.disk_usage(".").free / 2**30),
        "packages": {
            name: importlib.util.find_spec(name) is not None
            for name in ("numpy", "onnx", "cv2", "scipy", "onnxruntime")
        },
    }
    x = torch.randn(2048, 2048, dtype=torch.float16, device="cuda")
    for _ in range(5):
        y = x @ x.T
    torch.cuda.synchronize()
    start = time.perf_counter()
    for _ in range(30):
        y = x @ x.T
    torch.cuda.synchronize()
    info["fp16_matmul_ms"] = round(1000 * (time.perf_counter() - start) / 30, 3)
    info["finite"] = bool(torch.isfinite(y).all())
    url = "https://huggingface.co/RuteNL/SCRFD-face-detection-ONNX/resolve/3d9a1b3bc9f8a50635817929118fb9184f5bc30b/34g.onnx"
    try:
        with urllib.request.urlopen(
            urllib.request.Request(url, headers={"Range": "bytes=0-127"}), timeout=15
        ) as r:
            info["public_asset_read"] = len(r.read(128)) == 128
    except (OSError, ValueError) as exc:
        info["public_asset_read"] = type(exc).__name__
    print("PROJECT_G_PROBE", json.dumps(info), flush=True)
    del x, y
    torch.cuda.empty_cache()


if __name__ == "__main__":
    probe()
