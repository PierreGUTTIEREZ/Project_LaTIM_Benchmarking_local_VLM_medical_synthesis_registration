#!/usr/bin/env bash
set -euo pipefail
umask 077
root=$(cd "$(dirname "$0")/.." && pwd)
export LATIM_PROJECT_DIR="${LATIM_PROJECT_DIR:-$HOME/projets/groupe32}"
project=$LATIM_PROJECT_DIR
cache=${EMBEDDINGS_DIR:-$project/cache/embeddings-visuels-20261204}
output=${EMBEDDINGS_OUTPUT:-$project/runs/embeddings-ptvreg-20261130}
encoder=qwen
if [[ ${1:-} == --encoder ]]; then
    encoder=${2:?Indiquer le modèle visuel}
    shift 2
fi
case "$encoder" in
    qwen) ;;
    gemma|minicpm|nemotron|tencent|muse) output=$output/$encoder ;;
    *) printf 'Encodeur inconnu %s\n' "$encoder" >&2; exit 2 ;;
esac
vlm=$project/runs/benchmark-ptvreg-20261126
native=$cache/native-b12721
python=$native/.venv/bin/python
export MPLCONFIGDIR="$native/mpl-cache" OPENBLAS_NUM_THREADS=1 PYTHONUNBUFFERED=1
if [[ ! -x $python || ! -f $native/runtime.json ]]; then
    printf 'Installation manquante. Exécuter bash scripts/install_embeddings.sh.\n' >&2
    exit 2
fi
cd "$root"

case "${1:-}" in
    run)
        partition=${2:?Indiquer pilot ou exploratory}
        reservation=${3:?Indiquer le fichier de réservation du créneau}
        shift 3
        cuda_libs=$("$python" -c 'import json,sys; print(json.load(open(sys.argv[1]))["cuda_libs"])' "$native/runtime.json")
        export LD_LIBRARY_PATH="$cuda_libs${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
        exec "$python" embedding_benchmark.py run --partition "$partition" --output "$output" \
            --model-dir "$cache" --encoder "$encoder" --reservation "$reservation" "$@"
        ;;
    report)
        partition=${2:?Indiquer pilot ou exploratory}
        shift 2
        common=$("$python" -c 'import json,sys; print(json.load(open(sys.argv[1]))["common"])' "$vlm/format_fixe.json")
        exec "$python" scripts/embedding_report.py --embeddings "$output/$partition" \
            --manifest "$vlm/$common-orientation-v2/manifest-placement-strong.json" \
            --vlm-run "$vlm/$partition" --output "$output/rapport-$partition" "$@"
        ;;
    compare)
        partition=${2:?Indiquer pilot ou exploratory}
        shift 2
        comparison_root=${EMBEDDINGS_OUTPUT:-$project/runs/embeddings-ptvreg-20261130}
        exec "$python" scripts/embedding_report.py compare --root "$comparison_root" --partition "$partition" \
            --output "$comparison_root/comparaison-$partition" "$@"
        ;;
    freeze)
        exec "$python" embedding_benchmark.py freeze --output "$output"
        ;;
    plan|check-inputs|qualify-cpu)
        action=$1
        shift
        export CUDA_VISIBLE_DEVICES=
        if [[ $action == qualify-cpu ]]; then
            set -- --model-dir "$cache" --encoder "$encoder" "$@"
        fi
        exec nice -n 15 ionice -c3 "$python" embedding_benchmark.py "$action" "$@"
        ;;
    *)
        printf 'Usage\n  %s [--encoder MODEL] run {pilot|exploratory} RESERVATION [OPTIONS]\n' "$0" >&2
        printf '  %s {plan|check-inputs|qualify-cpu|report|freeze|compare} [OPTIONS]\n' "$0" >&2
        exit 2
        ;;
esac
