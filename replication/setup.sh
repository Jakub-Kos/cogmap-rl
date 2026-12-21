#!/usr/bin/env bash
# Set up the environment on Linux (tested on Fedora). Needs git and Python 3.12 (numpy<2 rules out the newest Python):
#   sudo dnf install git python3.12
# Run from anywhere:   bash replication/setup.sh
#
# Installs CPU torch. With batch size 1 and a Python loop over time steps a GPU is not expected to help.
set -euo pipefail
cd "$(dirname "$0")/.."

[ -f third_party/pRNN/setup.py ] || git submodule update --init third_party/pRNN   # their code, pinned in this repository (already in the zip)

python3.12 -m venv .venv
py=.venv/bin/python
"$py" -m pip install -q --upgrade pip
# same versions as on the Windows laptop; torch from the CPU index
grep -vE "^(-e|torch|torchvision|colorama|pywin32)" replication/requirements.lock.txt | tr -d '\r' > .requirements.linux.txt
"$py" -m pip install -q torch==2.15.0 torchvision==0.29.2 --index-url https://download.pytorch.org/whl/cpu
"$py" -m pip install -q -r .requirements.linux.txt
"$py" -m pip install -q --no-deps -e ./third_party/pRNN
"$py" -c "import prnn.utils.predictiveNet; print('ok')"
nproc; free -h; df -h .
