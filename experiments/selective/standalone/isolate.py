"""Run under python -I -B -c in a directory with only two supplied files."""

import contextlib
import hashlib
import io
import json
import os
import sys
from pathlib import Path

if not sys.flags.isolated:
    raise RuntimeError("Must start in isolated mode")
root = Path.cwd()
app = root / "face-cert.pyz"
if set(root.iterdir()) != {app, root / "source.onnx"}:
    raise RuntimeError("Expected only archive and single input model")
sys.path.insert(0, str(app))
library_roots = tuple(Path(p).resolve() for p in sys.path[1:] if p)
allowed = {
    app,
    root / "source.onnx",
    root / "out.onnx",
    root / "out.onnx.face-cert.json",
}
opened = set()
violations = []


def audit(event, args):
    if event.startswith(("socket.", "subprocess.", "os.system", "os.exec")):
        violations.append(event)
        raise RuntimeError("Network or subprocess action")
    if event != "open" or not isinstance(args[0], (str, bytes)):
        return
    target = Path(os.fsdecode(args[0])).resolve()
    if target in allowed:
        opened.add(target.name)
        return
    if any(target.is_relative_to(x) for x in library_roots):
        return
    if target in {
        Path(os.devnull),
        Path("/dev/urandom"),
        Path("/proc/cpuinfo"),
        Path("/System/Library/CoreServices/SystemVersion.plist"),
    }:
        return
    violations.append(str(target))
    raise RuntimeError("Unexpected external file " + str(target))


sys.addaudithook(audit)
from facecert import runtime


def run(argv, ok=True):
    out, err = io.StringIO(), io.StringIO()
    with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
        status = runtime.main(argv)
    if (status == 0) != ok:
        raise RuntimeError(f"{argv}: {status} {out.getvalue()} {err.getvalue()}")
    return json.loads(out.getvalue()) if ok else err.getvalue()


arch = sys.argv[1]
wrong = "yunet" if arch != "yunet" else "scrfd"
options = ["source.onnx", "--arch", arch, "--out", "out.onnx"]
msg = run(["run", "source.onnx", "--arch", wrong, "--out", "out.onnx"], False)
if "架構" not in msg or (root / "out.onnx").exists():
    raise RuntimeError("Wrong layout was not refused before writing")
decision = run(["run", *options])
verify = run(["verify", *options])
if verify["status"] != "verified":
    raise RuntimeError("Failed to reproduce receipt")
again = run(["run", "out.onnx", "--arch", arch, "--out", "second.onnx"], False)
if "重複" not in again or violations:
    raise RuntimeError(
        "Failed isolation or repeated-application check " + str(violations)
    )
if "experiments" in sys.modules or "onnxruntime" in sys.modules or "cv2" in sys.modules:
    raise RuntimeError("Imported a prohibited dependency")
if opened != {p.name for p in allowed}:
    raise RuntimeError("Expected four distinct local files " + str(opened))
decision["sha256_recomputed"] = hashlib.sha256(
    (root / "out.onnx").read_bytes()
).hexdigest()
decision["isolated_opens"] = sorted(opened)
decision["wrong_architecture_rejected"] = True
decision["sidecar_rejected_repeat"] = True
print(json.dumps(decision))
