#!/bin/sh
# Requires a completed Project G v1.2 installation and local curated AgeDB data.
set -eu
cd "$(dirname "$0")/../.."
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
py=.venv/bin/python
sh experiments/cvrm/build.sh
"$py" -m unittest -v experiments.cvrm.checks
"$py" -m experiments.cvrm.age_maps
"$py" -m experiments.cvrm.data
for seed in 137 281 523; do
    "$py" -m experiments.cvrm.train --seed "$seed"
    "$py" -m experiments.cvrm.train --ford --seed "$seed"
done
"$py" -m experiments.cvrm.measure
"$py" -m experiments.cvrm.report
