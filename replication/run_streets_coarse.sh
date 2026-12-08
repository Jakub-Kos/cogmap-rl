#!/usr/bin/env bash
# Step 4: street grid with our observation (streets_export.py), trained with city_train.py (their network code, our LSTM).
#
#   ./run_streets_coarse.sh <Masked|NextStep> <seed> <sequences> [threads]
#
set -euo pipefail
[ $# -ge 3 ] || { sed -n 2,5p "$0"; exit 1; }
variant=$1 seed=$2 seqs=$3 threads=${4:-2}

root=$(cd "$(dirname "$0")" && pwd)
repo=$(dirname "$root")
py="$repo/.venv/bin/python"
[ -x "$py" ] || py="$repo/.venv/Scripts/python.exe"

cd "$root"
mkdir -p runs/city runs/logs
[ -f runs/city/streets_coarse.npz ] || "$py" -W ignore streets_export.py 6 runs/city/streets_coarse.npz
export MPLBACKEND=Agg PYTHONUNBUFFERED=1 OMP_NUM_THREADS="$threads" MKL_NUM_THREADS="$threads"
"$py" -W ignore city_train.py runs/city/streets_coarse.npz --variant "$variant" --seed "$seed" --sequences "$seqs" \
    --every 2000 --threads "$threads" --out "runs/city/Coarse-$variant-s$seed" > "runs/logs/Coarse-$variant-s$seed.log" 2>&1
