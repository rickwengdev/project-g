#!/bin/sh
# Apple Silicon. Run from a checkout with .venv created from requirements.lock.
set -eu
cd "$(dirname "$0")/../.."
py=.venv/bin/python
test -x "$py" || { echo 'Install requirements.lock in .venv first.' >&2; exit 1; }
export VECLIB_MAXIMUM_THREADS=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
./build_native.sh
"$py" -m experiments.frontier.assets scrfd10 scrfd34 scrfd34plain wider_face_val.mat wider_easy_val.mat wider_medium_val.mat wider_hard_val.mat
"$py" -m experiments.single.dataset
"$py" -m experiments.single.cache scrfd10 scrfd34
for key in scrfd10 scrfd34; do
    "$py" -m experiments.single.sweep "$key"
    "$py" -m experiments.single.margin "$key"
    "$py" -m experiments.single.center "$key"
    "$py" -m experiments.single.directional "$key"
done
for tag in folded margin center directional; do
    "$py" -m experiments.single.ablation scrfd10 scrfd34 --tag "$tag"
    if test "$tag" != directional; then
        "$py" -m experiments.single.deploy scrfd10 scrfd34 --tag "$tag"
        "$py" -m experiments.single.audit scrfd10 scrfd34 --tag "$tag"
    fi
done
"$py" -m experiments.frontier.collect scrfd34plain_640
"$py" -m experiments.frontier.wider_ap scrfd34plain_640
"$py" -m experiments.single.plain
"$py" -m experiments.single.reserve scrfd10 scrfd34
"$py" -m experiments.single.mechanism scrfd10 scrfd34
"$py" -m experiments.single.contrasts
"$py" -m unittest -v experiments.single.checks
"$py" -m experiments.single.timing scrfd10 scrfd34 scrfd34plain
"$py" -m experiments.single.tables
