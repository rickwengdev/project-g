#!/bin/sh
# Use a separate checkout snapshot so that recorded holdouts are never overwritten.
set -eu
cd "$(dirname "$0")/../.."
py="$PWD/.venv/bin/python"
test -x "$py" || { echo "Install requirements.lock in .venv first" >&2; exit 1; }
mkdir -p data/direction
dest=$(mktemp -d "$PWD/data/direction/rebuild.XXXXXXXX")
echo "Isolated reproduction at $dest"
git archive HEAD -- . ':(exclude)reports/direction' | tar -xf - -C "$dest"
cd "$dest"
test -f experiments/direction/followup.py
test ! -f reports/direction/freeze.json
if test "${1:-}" = "--snapshot-only";then exit;fi
export VECLIB_MAXIMUM_THREADS=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
./build_native.sh
"$py" -m experiments.frontier.assets scrfd34plain scrfd34 scrfd10 retina50 wider_face_val.mat wider_easy_val.mat wider_medium_val.mat wider_hard_val.mat
"$py" -m experiments.single.dataset
"$py" -m experiments.direction.assets
"$py" -c "from experiments.single.cache import collect; collect('scrfd34plain', ('fit','dev'))"
"$py" -m experiments.frontier.collect scrfd34plain_640 scrfd34_640 scrfd10_640 retina50_640
"$py" -m experiments.direction.base
"$py" -m experiments.direction.rivals yolo5m yolo11m
"$py" -m experiments.direction.fit
"$py" -m experiments.direction.extent
"$py" -m experiments.direction.rank
"$py" -m experiments.direction.blind --seal
"$py" -m experiments.direction.infer
"$py" -m experiments.direction.public
"$py" -m experiments.direction.public --report
"$py" -m experiments.direction.followup lock
"$py" -m experiments.direction.followup collect
"$py" -m experiments.direction.followup public
"$py" -m experiments.direction.diagnostic
"$py" -m experiments.direction.blind
"$py" -m experiments.direction.followup fresh
"$py" -m experiments.direction.verify_results
"$py" -m unittest -v experiments.direction.checks
"$py" -m experiments.direction.timing
"$py" -m experiments.direction.report
if test "${1:-}" = "--hidden-test";then
    "$py" -m experiments.direction.submission
fi
