#!/bin/sh
# Single paid runtime, explicitly invoked, no Drive or GCP mounts.
set -eu
cd "$(dirname "$0")/../.."
umask 077
export COLAB_CLI_ASSIGN_RETRIES=0 COLAB_CLI_REQUEST_TIMEOUT=100
test -s data/colab/job.zip
remote=experiments/colab/remote.py
pointer=data/colab/latest
if test "${1:-}" = "--fixed-topology";then
    .venv/bin/python -c 'from experiments.colab.benchmark import verify; verify()'
    pointer=data/colab/latest-fixed
    remote=data/colab/remote-fixed.py
    sed '/^with subprocess.Popen(/i\
command.append("--fixed-topology")
' experiments/colab/remote.py > "$remote"
    grep -q 'command.append("--fixed-topology")' "$remote"
elif test "${1:-}" = "--fixed-no-distill";then
    .venv/bin/python -c 'from experiments.colab.benchmark import verify; verify()'
    pointer=data/colab/latest-nodistill
    remote=data/colab/remote-nodistill.py
    sed '/^with subprocess.Popen(/i\
command.extend(["--fixed-topology", "--no-distill"])
' experiments/colab/remote.py > "$remote"
    grep -q -- '--no-distill' "$remote"
elif test "$#" -ne 0;then
    echo 'Expected no arguments, --fixed-topology, or --fixed-no-distill' >&2
    exit 2
fi
session="projectg-$(date +%s)"
out="data/colab/$session"
mkdir "$out"
printf '%s\n' "$session" > "$pointer"
colab usage >"$out/before.txt"
cat "$out/before.txt"
colab new --gpu T4 -s "$session"
release() {
    colab stop -s "$session" || colab stop -s "$session" || echo 'Release failed, inspect this session'
    colab usage >"$out/after.txt" || return
    cat "$out/after.txt"
}
trap release EXIT
trap 'exit 130' INT TERM
colab usage
colab upload -s "$session" data/colab/job.zip job.zip
colab exec -s "$session" -f "$remote" --timeout 1150
colab download -s "$session" projectg/result.json "$out/result.json"
colab download -s "$session" projectg/student.onnx "$out/student.onnx" || colab download -s "$session" projectg/student.onnx "$out/student.onnx"
.venv/bin/python -c 'import json,sys,hashlib,pathlib; p=pathlib.Path(sys.argv[1]); r=json.loads((p/"result.json").read_text()); assert hashlib.sha256((p/"student.onnx").read_bytes()).hexdigest()==r["onnx_sha256"]; print("Model digest verified",r["onnx_sha256"])' "$out"
