#!/bin/sh
# Rebuild in an isolated checkout. Published receipts remain unchanged.
set -eu
cd "$(dirname "$0")/../.."
base="$PWD"
py="$base/.venv/bin/python"
test -x "$py" || { echo 'Install requirements.lock in .venv' >&2;exit 1; }
mkdir -p data/robust
dest=$(mktemp -d "$base/data/robust/rebuild.XXXXXXXX")
echo "Isolated run at $dest"
export VECLIB_MAXIMUM_THREADS=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
if test "${1:-}" = "--from-scratch";then
    git archive HEAD -- . ':(exclude)reports/direction' ':(exclude)reports/robust' | tar -xf - -C "$dest"
    cd "$dest"
    ./build_native.sh
    "$py" -m experiments.frontier.assets scrfd34plain scrfd34 scrfd10 retina50 wider_face_val.mat wider_easy_val.mat wider_medium_val.mat wider_hard_val.mat
    "$py" -m experiments.single.dataset
    "$py" -m experiments.direction.assets
    "$py" -c "from experiments.single.cache import collect; collect('scrfd34plain', ('fit','dev'))"
    "$py" -m experiments.frontier.collect scrfd34plain_640 scrfd34_640 scrfd10_640 retina50_640
    for mod in base 'rivals yolo5m yolo11m' fit extent rank 'blind --seal' infer public 'public --report' 'followup lock' 'followup collect' blind 'followup fresh'; do
        # Only fixed, local module names and arguments from the list above.
        "$py" -m experiments.direction.$mod
    done
else
    git archive HEAD -- . ':(exclude)reports/robust' | tar -xf - -C "$dest"
    cd "$dest"
    mkdir -p data
    for f in direction single frontier val.zip split.zip;do
        test -e "$base/data/$f" || { echo "Missing prior data/$f. Use --from-scratch." >&2;exit 1; }
        ln -s "$base/data/$f" "data/$f"
    done
    ./build_native.sh
fi
test ! -f reports/robust/freeze.json
mkdir -p data/robust reports/robust
test -f experiments/robust/extra_data.py
if test "${1:-}" = "--snapshot-only";then exit;fi
for mod in data panels cache learn selection strata finalize lock infer replay evaluate extra_data protect;do
    "$py" -m "experiments.robust.$mod"
done
"$py" -m experiments.robust.follow lock
"$py" -m experiments.robust.follow collect
"$py" -m experiments.robust.follow report
"$py" -m experiments.robust.run
"$py" -m experiments.robust.follow run
"$py" -m unittest -v experiments.robust.checks
"$py" -m experiments.robust.diagnostics
"$py" -m experiments.robust.timing
"$py" -m experiments.robust.report
