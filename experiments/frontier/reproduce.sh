#!/bin/sh
# Requires the local Apple Silicon v1.2 research build and aeon environment.
set -eu
cd "$(dirname "$0")/../.."
export VECLIB_MAXIMUM_THREADS=1 OPENBLAS_NUM_THREADS=1 NUMBA_NUM_THREADS=1 OMP_NUM_THREADS=1
py=.venv/bin/python
aeon=data/phase2/aeon/bin/python
test -x "$aeon" || { echo "Set up the phase2 aeon environment first." >&2; exit 1; }
test -s data/silicon.npz || { echo "Reproduce v1.2 first." >&2; exit 1; }
./build_native.sh
./experiments/cvrm/build.sh
"$py" -m experiments.frontier.assets
"$py" -m experiments.frontier.collect scrfd25_640 scrfd10_640 scrfd34_640 retina50_640 scrfd10_1280 scrfd05_1920
"$py" -m experiments.frontier.wider_ap scrfd05_640 scrfd25_640 scrfd10_640 scrfd34_640 retina50_640 scrfd10_1280 scrfd05_1920 yolo yunet edge
"$py" -m experiments.frontier.pyramid
"$py" -m experiments.frontier.paired
"$py" -m experiments.frontier.face_cache
"$py" -m experiments.frontier.external age_r100 age_r50 lfw_r100 lfw_r50 mivolo
"$py" -m experiments.frontier.identity
"$py" -m experiments.frontier.age
"$py" -m experiments.frontier.age_fusion
"$aeon" -m experiments.frontier.series 0
"$aeon" -m experiments.frontier.series 1
"$aeon" -m experiments.frontier.series
"$py" -m experiments.frontier.timing
"$py" -m unittest -v experiments.frontier.checks
"$py" -m experiments.frontier.smoke --coreml
./face --frontier --coreml --precise-age demo
"$py" -m experiments.frontier.report
