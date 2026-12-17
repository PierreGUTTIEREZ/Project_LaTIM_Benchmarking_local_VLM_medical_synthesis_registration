#!/usr/bin/env bash
set -euo pipefail
umask 077
root=$(cd "$(dirname "$0")/.." && pwd)
export LATIM_PROJECT_DIR="${LATIM_PROJECT_DIR:-$HOME/projets/groupe32}"
project=$LATIM_PROJECT_DIR
base=$project/cache/embeddings-visuels-20261204/native-b12721
mech=$project/cache/embeddings-mecanistes-20261204
python=$base/.venv/bin/python
cuda_libs=$("$python" -c 'import json,sys; print(json.load(open(sys.argv[1]))["cuda_libs"])' "$base/runtime.json")
export LD_LIBRARY_PATH="$mech:$cuda_libs"
export PYTHONPATH="$mech/probe-deps:$root"
export MECH_TORCH_SITE="${MECH_TORCH_SITE:-$project/dev/elias/recalage/.venv/lib/python3.12/site-packages}"
export MPLCONFIGDIR="$mech/mpl-cache" OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 PYTHONUNBUFFERED=1
cd "$root"
exec "$python" mechanistic_benchmark.py "$@"
