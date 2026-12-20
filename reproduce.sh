#!/bin/sh
set -eu
cd "$(dirname "$0")"
py=.venv/bin/python
"$py" fetch.py
"$py" make_age.py
"$py" quantize.py
"$py" dataset.py scrfd
"$py" train.py scrfd
"$py" dataset.py
"$py" train.py
"$py" baselines.py
"$py" evaluate.py
"$py" wider.py
VECLIB_MAXIMUM_THREADS=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 "$py" latency.py
VECLIB_MAXIMUM_THREADS=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 "$py" detector_latency.py
"$py" report.py
./build_portrait.sh
VECLIB_MAXIMUM_THREADS=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 "$py" compare_portrait.py
"$py" -m unittest -v
./face demo
shasum -a 256 models/det_int8.onnx models/det_500m.onnx models/w600k_mbf.onnx models/age_features.onnx models/project_g.npz models/project_g_fp32.npz > reports/SHA256SUMS
