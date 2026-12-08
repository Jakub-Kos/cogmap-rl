#!/usr/bin/env bash
# Step 5: train on a piece of the Copenhagen graph (or the whole city) with city_train.py (their network code, our LSTM).
#
#   ./run_city.sh <world.npz> <Masked|NextStep> <seed> <sequences> [threads]
#
set -euo pipefail
[ $# -ge 4 ] || { sed -n 2,5p "$0"; exit 1; }
world=$1 variant=$2 seed=$3 seqs=$4 threads=${5:-2}

root=$(cd "$(dirname "$0")" && pwd)
repo=$(dirname "$root")
py="$repo/.venv/bin/python"
[ -x "$py" ] || py="$repo/.venv/Scripts/python.exe"

name="City-$(basename "$world" .npz)-$variant-s$seed"
cd "$root"
mkdir -p runs/city runs/logs
export MPLBACKEND=Agg PYTHONUNBUFFERED=1 OMP_NUM_THREADS="$threads" MKL_NUM_THREADS="$threads"
"$py" -W ignore city_train.py "$world" --variant "$variant" --seed "$seed" --sequences "$seqs" \
    --every 2000 --threads "$threads" --out "runs/city/$name" > "runs/logs/$name.log" 2>&1
