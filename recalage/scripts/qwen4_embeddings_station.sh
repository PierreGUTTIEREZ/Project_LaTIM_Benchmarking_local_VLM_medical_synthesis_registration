#!/usr/bin/env bash
set -euo pipefail
umask 077
root=$(cd "$(dirname "$0")/.." && pwd)
export LATIM_PROJECT_DIR="${LATIM_PROJECT_DIR:-$HOME/projets/groupe32}"
project=$LATIM_PROJECT_DIR
python=$project/cache/embeddings-visuels-20261204/native-b12721/.venv/bin/python
model=$project/models/qwen4-35b-a3b-q6
native=$model/native-b12973
source_runtime=$model/runtime/b12973-cuda12.8
output=$project/runs/embeddings-mecanistes-qwen4-20261204
export LD_LIBRARY_PATH="$native/trace:$source_runtime/llama-b12973:$source_runtime/cudart-llama-b12973-bin-ubuntu-cuda-12.8-x64"
export PYTHONPATH="$project/cache/embeddings-mecanistes-20261204/probe-deps:$root"
export MECH_TORCH_SITE="${MECH_TORCH_SITE:-$project/dev/elias/recalage/.venv/lib/python3.12/site-packages}"
export MPLCONFIGDIR="$project/cache/embeddings-mecanistes-20261204/mpl-cache"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 PYTHONUNBUFFERED=1
action=${1:-}
if [[ -z "$action" ]]; then
    printf 'Usage: %s benchmark --reservation FICHIER | compare | plan | COMMANDE\n' "$0" >&2
    exit 2
fi
shift
cd "$root"
mechanistic=("$python" mechanistic_benchmark.py)
qwen4=(--models qwen4 --model-dir "$model" --instrument "$native/trace/runtime.json" --output "$output")
case "$action" in
    benchmark)
        if [[ $# != 2 || $1 != --reservation || ! -f $2 ]]; then
            printf 'Usage: %s benchmark --reservation FICHIER\n' "$0" >&2
            exit 2
        fi
        "${mechanistic[@]}" run "${qwen4[@]}" "$@"
        exec "$python" -m scripts.mechanistic.compare_qwen4
        ;;
    compare)
        exec "$python" -m scripts.mechanistic.compare_qwen4 "$@"
        ;;
    *)
        exec "${mechanistic[@]}" "$action" "${qwen4[@]}" "$@"
        ;;
esac
