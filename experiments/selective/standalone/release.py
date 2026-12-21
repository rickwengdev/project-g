"""Check release parity, run with only five dependency packages, and build a ZIP."""

import hashlib
import io
import json
import shutil
import subprocess
import sys
import sysconfig
import tempfile
import unittest
from importlib.metadata import version
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile, ZipInfo

from . import test_standalone
from .build import OUT, TOOL, WORK, weights
from .validation import write_report

ZIP = OUT / "face-cert-offline.zip"
DRIVER = """
import sys,runpy
from pathlib import Path
if not sys.flags.isolated or not sys.flags.no_site:
    raise RuntimeError("Expected isolated interpreter without site packages")
deps = str(Path("deps").resolve())
sys.path.insert(0,deps)
if any("site-packages" in p for p in sys.path):
    raise RuntimeError("Unexpected package root")
sys.argv=["face-cert.pyz",*sys.argv[1:]]
runpy.run_path("face-cert.pyz",run_name="__main__")
"""


def _sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def minimal(smoke):
    """Use symlinks to local library installations, never copying them to the ZIP."""
    site = Path(sysconfig.get_path("purelib"))
    available = {}
    for line in (OUT / "requirements.txt").read_text().splitlines():
        k, v = line.split("==")
        if v != version(k):
            raise ValueError("Inconsistent package version for " + k)
        available[k] = v
    modules = ["numpy", "scipy", "onnx", "google/protobuf", "ml_dtypes"]
    for name in ("google/_upb", "numpy.libs", "scipy.libs", "onnx.libs"):
        if (site / name).is_dir():
            modules.append(name)
    student = smoke["summary"]["actual_student"]
    paths = weights(student)
    outcomes = {}
    for key in (
        "scrfd05",
        "ys05",
        "y5n",
        "m6n",
        "y7s",
        "yolo8n",
        "yolo11n",
        "yolo12s",
        "yunet",
        "retina50",
        "yv2",
        "slim1" if student else "check",
    ):
        with tempfile.TemporaryDirectory(dir=WORK) as directory:
            tmp = Path(directory)
            for name in modules:
                target = tmp / "deps" / name
                target.parent.mkdir(parents=True, exist_ok=True)
                target.symlink_to(site / name, target_is_directory=True)
            shutil.copyfile(TOOL, tmp / "face-cert.pyz")
            shutil.copyfile(paths[key], tmp / "original.onnx")
            out = []
            for mode in ("run", "verify"):
                command = [
                    sys.executable,
                    "-I",
                    "-B",
                    "-S",
                    "-c",
                    DRIVER,
                    mode,
                    "original.onnx",
                    "--arch",
                    smoke["rows"][key]["arch"],
                    "--out",
                    "updated.onnx",
                ]
                result = subprocess.run(
                    command,
                    cwd=tmp,
                    text=True,
                    capture_output=True,
                    timeout=60,
                    check=False,
                )
                if result.returncode != 0:
                    raise RuntimeError(result.stderr)
                out.append(json.loads(result.stdout))
            if out[0]["status"] != "written" or out[1]["status"] != "verified":
                raise ValueError("Incomplete minimal environment check")
            result = _sha(tmp / "updated.onnx")
            if any(item["output_sha256"] != result for item in out):
                raise ValueError("Different minimal-environment artifact")
            if result != smoke["rows"][key]["output_sha256"]:
                raise ValueError("Minimal environment disagrees with native compiler")
            outcomes[key] = result
    return {
        "scenarios": outcomes,
        "versions": available,
        "isolated_no_site": True,
        "run_and_verify": True,
    }


def release(student=False):
    bundle = json.loads((OUT / "bundle.json").read_text())
    smoke = json.loads((OUT / "smoke.json").read_text())
    if (
        bundle["sha256"] != _sha(TOOL)
        or smoke["summary"]["bundle_sha256"] != bundle["sha256"]
    ):
        raise ValueError("Re-run smoke with this exact bundle")
    if student and not smoke["summary"]["actual_student"]:
        raise ValueError("No student in smoke")
    if any(
        not all(
            row[k]
            for k in (
                "reference_proof_equal",
                "native_compiler_bytes_equal",
                "sidecar_rejected_repeat",
                "wrong_architecture_rejected",
            )
        )
        for row in smoke["rows"].values()
    ):
        raise ValueError("Incomplete isolation")
    result = minimal(smoke)
    info = io.StringIO()
    suite = unittest.defaultTestLoader.loadTestsFromTestCase(test_standalone.Portable)
    names = [str(case).split()[0] for case in suite]
    checks = unittest.TextTestRunner(stream=info, verbosity=2).run(suite)
    if not checks.wasSuccessful() or checks.skipped or checks.testsRun != len(names):
        raise ValueError(info.getvalue())
    files = [TOOL, OUT / "requirements.txt", OUT / "README.md", OUT / "bundle.json"]
    with ZipFile(ZIP, "w", ZIP_DEFLATED) as z:
        for p in sorted(files):
            entry = ZipInfo(p.name, (2026, 12, 20, 0, 0, 0))
            entry.external_attr = 0o100644 << 16
            z.writestr(entry, p.read_bytes(), compress_type=ZIP_DEFLATED)
    with ZipFile(ZIP) as z:
        if z.testzip() or sorted(z.namelist()) != sorted(x.name for x in files):
            raise RuntimeError("Unexpected ZIP contents")
        for p in files:
            if z.read(p.name) != p.read_bytes():
                raise RuntimeError("ZIP contents changed")
    details = {
        "bundle_sha256": bundle["sha256"],
        "zip_sha256": _sha(ZIP),
        "zip_bytes": ZIP.stat().st_size,
        "contents_sha256": {p.name: _sha(p) for p in files},
        "smoke_sha256": _sha(OUT / "smoke.json"),
        "smoke_cases": smoke["summary"]["cases"],
        "minimal": result,
        "tests_passed": checks.testsRun,
        "tests": names,
    }
    (OUT / "release.json").write_text(json.dumps(details, indent=2) + "\n")
    write_report(smoke, details)
    print(
        "Verified",
        len(names),
        "unit tests",
        details["smoke_cases"],
        "isolated cases",
        _sha(ZIP),
    )


if __name__ == "__main__":
    import argparse

    p = argparse.ArgumentParser()
    p.add_argument("--student", action="store_true")
    release(p.parse_args().student)
