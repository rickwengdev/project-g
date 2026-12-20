#!/bin/sh
set -eu
cd "$(dirname "$0")"
py=.venv/bin/python
"$py" fetch.py --portrait-only
"$py" quantize.py
"$py" portrait.py
"$py" prepare_portraits.py
"$py" curate.py
"$py" train_portrait.py
"$py" -m unittest -v test_portrait
./face --portrait demo
shasum -a 256 models/det_int8.onnx models/portrait_encoder.onnx models/project_g_portrait.npz > reports/SHA256SUMS.portrait
