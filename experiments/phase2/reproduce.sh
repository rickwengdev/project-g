#!/bin/sh
set -eu
cd "$(dirname "$0")/../.."
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 NUMBA_NUM_THREADS=1
py=.venv/bin/python
aeon=data/phase2/aeon/bin/python
test -x "$aeon" || { echo "Create the aeon virtual environment first (experiments/phase2/README.md)." >&2; exit 1; }
test -s data/cross/input_ford.npz && test -s data/cross/ford_137_cross.pt || { echo "Run the first CVRM study first." >&2; exit 1; }
./experiments/cvrm/build.sh
./experiments/phase2/build.sh
"$py" -m unittest -v experiments.cvrm.checks experiments.phase2.checks
"$py" -m experiments.phase2.data
for seed in 137 281 523 733 947; do
    "$py" -m experiments.phase2.study --seed "$seed"
done
for shard in 0 1 2; do "$py" -m experiments.phase2.ssm "$shard"; done
"$aeon" -m experiments.phase2.rocket
"$py" -m experiments.phase2.verify_panel
"$aeon" -m experiments.phase2.extension
"$py" -m experiments.phase2.legacy 137 281 523 733 947
"$py" -m experiments.phase2.legacy_metrics
"$py" -m experiments.phase2.diagnose
"$py" -m experiments.phase2.hardware --device cpu
if "$py" -c 'import sys,torch; sys.exit(not torch.backends.mps.is_available())'; then
    "$py" -m experiments.phase2.hardware --device mps
fi
if "$py" -c 'import sys,torch; sys.exit(not torch.cuda.is_available())'; then
    "$py" -m experiments.phase2.hardware --device cuda
fi
