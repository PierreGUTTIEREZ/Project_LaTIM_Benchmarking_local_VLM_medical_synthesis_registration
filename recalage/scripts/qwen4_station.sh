#!/usr/bin/env bash
set -euo pipefail
umask 077
root=$(cd "$(dirname "$0")/.." && pwd)
export LATIM_PROJECT_DIR="${LATIM_PROJECT_DIR:-$HOME/projets/groupe32}"
project=$LATIM_PROJECT_DIR
python=$project/cache/embeddings-visuels-20261204/native-b12721/.venv/bin/python
export PYTHONPATH="$project/cache/embeddings-mecanistes-20261204/probe-deps:$root"
export MPLCONFIGDIR="$project/cache/embeddings-mecanistes-20261204/mpl-cache"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 PYTHONUNBUFFERED=1
cd "$root"
if [[ "${1:-}" == all ]]; then
    if [[ $# != 3 || $2 != --reservation || ! -f $3 ]]; then
        printf 'Usage: %s all --reservation FICHIER\n' "$0" >&2
        exit 2
    fi
    shift
    bash scripts/qwen4_embeddings_station.sh benchmark "$@"
    "$python" qwen4_benchmark.py run "$@"
    exec bash scripts/qwen4_embeddings_station.sh report --device cpu --vlm-root "$project/runs/qwen4-ptvreg-20261204/rapport/mosaic3" --report-name rapport-avec-jugements
fi
exec "$python" qwen4_benchmark.py "$@"
