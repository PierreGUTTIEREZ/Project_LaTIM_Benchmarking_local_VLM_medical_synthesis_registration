#!/usr/bin/env bash
# Run under the station's GPU flock. Each result is written before the next request.
set -eu
out=${1:?campaign directory required}
shift
release="$HOME/projets/groupe32/releases/20261106-7b5f15d85c19/recalage"
python="$release/.venv/bin/python"
export PYTHONPATH="$release" PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=2

if [[ $(ollama ps | wc -l) -ne 1 ]] ||
   [[ $(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits) -gt 1100 ]]; then
    echo 'GPU occupied at start'
    exit 75
fi
date -Iseconds
nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv

eligible=()
for model in "$@"; do
    if "$python" -u "$out/volumetric.py" "$out" pilot --model "$model" &&
       "$python" - "$out" "$model" <<'PY'
from pathlib import Path
import sys
from common import read_json

root, model = Path(sys.argv[1]), sys.argv[2]
rows = [r for r in read_json(root / 'manifest.json')['records']
        if r['patient'] <= 2 and r['format'] != 'axial3']
statuses = [(r, read_json(root / 'judgments' / model / f"{r['id']}.json")['status']) for r in rows]
strata = {(r['patient'], r['format'], r['task']) for r, s in statuses if s == 'ok'}
print(f'{model}: pilot {sum(s == "ok" for r, s in statuses)}/{len(rows)} valid, strata {len(strata)}/12')
sys.exit(len(strata) != 12)
PY
    then
        eligible+=("$model")
    else
        echo "$model: technical pilot failed; inspect the log"
    fi
done

complete=()
for model in "${eligible[@]}"; do
    if "$python" -u "$out/volumetric.py" "$out" extension --model "$model"; then
        complete+=("$model")
    else
        echo "$model: extension interrupted"
    fi
done

for model in "${complete[@]}"; do
    "$python" -u "$out/volumetric.py" "$out" extra --model "$model" || echo "$model: supplementary comparison interrupted"
done
printf 'Extension finished for: %s\n' "${complete[*]}"
date -Iseconds
[[ ${#complete[@]} -eq $# ]]
