#!/usr/bin/env bash
# Step 1: train one network with the paper's settings (v2, Table 1), through their unchanged trainNet.py.
#
#   ./run.sh <Masked|NextStep> <seed> <epochs> <sequences per epoch> [threads]
#
# Total sequences = epochs x sequences per epoch. Each epoch ends with an evaluation (about 5 min) and a save.
# Walks are generated while training, so no stored data and little disk are needed.
# Output: runs/nets/<name>/ (networks, pickle) and runs/logs/<name>.log, inside this folder.
set -euo pipefail
[ $# -ge 4 ] || { sed -n 2,8p "$0"; exit 1; }
type=$1 seed=$2 epochs=$3 trials=$4 threads=${5:-1}

root=$(cd "$(dirname "$0")" && pwd)
repo=$(dirname "$root")
py="$repo/.venv/bin/python"
[ -x "$py" ] || py="$repo/.venv/Scripts/python.exe"

name="${type}-s${seed}-${epochs}x${trials}"
mkdir -p "$root/runs/logs"
cd "$root/runs"
export MPLBACKEND=Agg PYTHONUNBUFFERED=1 OMP_NUM_THREADS="$threads" MKL_NUM_THREADS="$threads"
"$py" -W ignore "$repo/third_party/pRNN/examples/trainNet.py" \
    --pRNNtype "$type" --seed "$seed" \
    --noDataLoader --seqdur 600 --bptttrunc 600 --bias_lr 0.1 \
    --numepochs "$epochs" --numtrials "$trials" \
    --savefolder "$name/" > "logs/$name.log" 2>&1
