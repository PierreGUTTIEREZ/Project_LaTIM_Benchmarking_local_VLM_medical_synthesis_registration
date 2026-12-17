#!/usr/bin/env bash
# Pilote seulement : sauvegarde continue, analyse CPU et sortie, sans agent Codex.
set -euo pipefail
cd "$(dirname "$0")/.."
export LATIM_RUN_DIR="${LATIM_RUN_DIR:-${LATIM_PROJECT_DIR:-$HOME/projets/groupe32}/runs}"
base=$LATIM_RUN_DIR
python="${LATIM_PYTHON:-.venv/bin/python}"
run="$base/pilot-20261106-v2"
mkdir -p "$run"
trap 'printf "exit_code=%s\n" "$?" > "$run/process-exit.txt"' EXIT
CUDA_VISIBLE_DEVICES= "$python" scripts/check_ready.py
"$python" benchmark.py pilot \
  --renders "$base/renders-v1" --models "$base/models.json" \
  --out "$run" --reservation "$base/reservation-pilot-20261106-v2.json"
CUDA_VISIBLE_DEVICES= "$python" analyze.py \
  --bank "$base/bank-v1" --benchmark "$run" --out "$base/analysis-pilot-20261106-v2"
