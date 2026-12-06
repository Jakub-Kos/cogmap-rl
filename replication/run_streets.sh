#!/usr/bin/env bash
# Step 3: as run.sh (paper settings, their trainNet.py), but in the street world (streets.py).
#
#   ./run_streets.sh <Masked|NextStep> <seed> <epochs> <sequences per epoch> [threads]
#
set -euo pipefail
[ $# -ge 4 ] || { sed -n 2,5p "$0"; exit 1; }
type=$1 seed=$2 epochs=$3 trials=$4 threads=${5:-1}

root=$(cd "$(dirname "$0")" && pwd)
repo=$(dirname "$root")
py="$repo/.venv/bin/python"
[ -x "$py" ] || py="$repo/.venv/Scripts/python.exe"

name="Streets-${type}-s${seed}-${epochs}x${trials}"
mkdir -p "$root/runs/logs"
cd "$root/runs"
export MPLBACKEND=Agg PYTHONUNBUFFERED=1 OMP_NUM_THREADS="$threads" MKL_NUM_THREADS="$threads"
"$py" -W ignore "$root/train_streets.py" \
    --env LRoom-Streets-18x18-v0 --pRNNtype "$type" --seed "$seed" \
    --noDataLoader --seqdur 600 --bptttrunc 600 --bias_lr 0.1 \
    --numepochs "$epochs" --numtrials "$trials" \
    --savefolder "$name/" > "logs/$name.log" 2>&1
