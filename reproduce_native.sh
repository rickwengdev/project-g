#!/bin/sh
# 'full' fetches and rebuilds the existing benchmark controls before the new experiments.
# 'cached' uses the same v1.1 research caches and reference files from this machine.
set -eu
cd "$(dirname "$0")"
export VECLIB_MAXIMUM_THREADS=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
py=.venv/bin/python
./build_native.sh
case "${1:-full}" in
    full) ./reproduce.sh ;;
    cached)
        for file in data/portraits.npz data/curated.npz data/references.npz data/predictions.jsonl data/val.zip data/split.zip data/agedb.tar.gz models/det_500m.onnx models/w600k_mbf.onnx models/project_g_portrait.npz; do
            test -f "$file" || { echo "Missing $file. Run ./reproduce_native.sh full" >&2; exit 1; }
        done ;;
    *) echo "Usage: ./reproduce_native.sh [full|cached]" >&2; exit 2 ;;
esac
"$py" wide_bench.py
"$py" audit_wide.py
"$py" prepare_silicon.py
"$py" train_silicon.py
"$py" bench_silicon.py
"$py" check_live.py
"$py" report_native.py
"$py" -m unittest -v
./face --native demo
shasum -a 256 models/det_500m.onnx models/w600k_mbf.onnx models/project_g_silicon.npz models/wide.npz > reports/SHA256SUMS.native
