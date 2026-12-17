#!/usr/bin/env bash
# Les commandes GPU utilisent le fichier de réservation du créneau coordonné.
set -euo pipefail
umask 077
cd "$(dirname "$0")/.."
export LATIM_PROJECT_DIR="${LATIM_PROJECT_DIR:-$HOME/projets/groupe32}"
export LATIM_RUN_DIR="${LATIM_RUN_DIR:-$LATIM_PROJECT_DIR/runs}"
export LATIM_PREPARED_DIR="${LATIM_PREPARED_DIR:-$LATIM_PROJECT_DIR/data/prepared}"
python="${LATIM_PYTHON:-.venv/bin/python}"
run=$LATIM_RUN_DIR
bank="$run/bank-v1"
renders="$run/renders-v1"
models="$run/models.json"
reservation="${LATIM_RESERVATION:-$run/reservation.json}"

case "${1:-help}" in
  help|-h|--help)
    echo 'Usage: bash scripts/run.sh prepare|inventory|seal|pilot|freeze|final|learning'
    exit 0
    ;;
  prepare|inventory|seal|pilot|freeze|final|learning) ;;
  *) printf 'Étape inconnue %s. Voir bash scripts/run.sh --help.\n' "$1" >&2; exit 2 ;;
esac

if ! command -v "$python" >/dev/null 2>&1; then
    printf 'Interpréteur introuvable %s. Installer le venv ou renseigner LATIM_PYTHON.\n' "$python" >&2
    exit 2
fi

case "$1" in
  prepare)
    CUDA_VISIBLE_DEVICES= "$python" data.py --raw "$LATIM_PROJECT_DIR/data/dirlab" --out "$LATIM_PREPARED_DIR"
    CUDA_VISIBLE_DEVICES= OMP_NUM_THREADS=4 "$python" registration.py --data "$LATIM_PREPARED_DIR" --out "$bank"
    CUDA_VISIBLE_DEVICES= "$python" render.py --bank "$bank" --out "$renders"
    ;;
  pilot)
    CUDA_VISIBLE_DEVICES= "$python" scripts/check_ready.py
    "$python" benchmark.py pilot --renders "$renders" --models "$models" --out "$run/pilot-v1" --reservation "$reservation"
    CUDA_VISIBLE_DEVICES= "$python" analyze.py --bank "$bank" --benchmark "$run/pilot-v1" --out "$run/analysis-pilot-v1"
    ;;
  freeze)
    "$python" benchmark.py freeze --pilot "$run/pilot-v1" --renders "$renders" --models "$models" --out "$run/frozen-v1.json"
    ;;
  final)
    CUDA_VISIBLE_DEVICES= "$python" scripts/check_ready.py
    "$python" benchmark.py final --renders "$renders" --frozen "$run/frozen-v1.json" --out "$run/benchmark-v1" --reservation "$reservation"
    CUDA_VISIBLE_DEVICES= "$python" analyze.py --bank "$bank" --benchmark "$run/benchmark-v1" --out "$run/analysis-final-v1" --include-test
    ;;
  learning)
    CUDA_VISIBLE_DEVICES= "$python" learning.py select --bank "$bank" --benchmark "$run/benchmark-v1" --out "$run/selections-v1"
    for method in vlm random oracle; do
      for seed in 32 33 34; do
        "$python" learning.py train --bank "$bank" --data "$LATIM_PREPARED_DIR" --selection "$run/selections-v1/${method}_${seed}.json" --out "$run/learning-v1/${method}_${seed}" --device cuda --reservation "$reservation"
      done
    done
    CUDA_VISIBLE_DEVICES= "$python" learning.py compare --runs "$run/learning-v1" --out "$run/analysis-learning-v1"
    ;;
  inventory)
    shift
    CUDA_VISIBLE_DEVICES= HF_HOME="${HF_HOME:-$LATIM_PROJECT_DIR/cache/huggingface}" \
      "$python" models.py --out "$models" "$@"
    ;;
  seal)
    CUDA_VISIBLE_DEVICES= "$python" scripts/check_ready.py --seal
    ;;
esac
