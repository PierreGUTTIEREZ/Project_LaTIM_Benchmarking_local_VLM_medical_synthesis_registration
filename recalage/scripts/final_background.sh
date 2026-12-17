#!/usr/bin/env bash
# Benchmark figé, puis analyse et rapport étudiant sur CPU, sans agent en attente.
set -euo pipefail
cd "$(dirname "$0")/.."
export LATIM_RUN_DIR="${LATIM_RUN_DIR:-${LATIM_PROJECT_DIR:-$HOME/projets/groupe32}/runs}"
base=$LATIM_RUN_DIR
python="${LATIM_PYTHON:-.venv/bin/python}"
run="$base/benchmark-final-20261106"
analysis="$base/analysis-final-20261106"
mkdir -p "$run"
trap 'printf "exit_code=%s\n" "$?" > "$run/process-exit.txt"' EXIT
CUDA_VISIBLE_DEVICES= "$python" scripts/check_ready.py
set +e
.venv/bin/python benchmark.py final --renders "$base/renders-v1" \
  --frozen "$base/frozen-final-20261106.json" --out "$run" \
  --reservation "$base/reservation-final-20261106.json"
benchmark_exit=$?
set -e
printf 'benchmark_exit_code=%s\n' "$benchmark_exit" > "$run/benchmark-exit.txt"
CUDA_VISIBLE_DEVICES= "$python" analyze.py --bank "$base/bank-v1" \
  --benchmark "$run" --out "$analysis" --include-test
CUDA_VISIBLE_DEVICES= "$python" scripts/final_report.py \
  --run "$run" --bank "$base/bank-v1" --analysis "$analysis"
exit "$benchmark_exit"
