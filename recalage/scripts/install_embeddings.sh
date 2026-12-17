#!/usr/bin/env bash
# Installation CPU dans le cache du groupe, à partir du runtime déjà présent sur latim5090.
set -euo pipefail
umask 077
root=$(cd "$(dirname "$0")/.." && pwd)
export LATIM_PROJECT_DIR="${LATIM_PROJECT_DIR:-$HOME/projets/groupe32}"
project=$LATIM_PROJECT_DIR
cache=${EMBEDDINGS_DIR:-$project/cache/embeddings-visuels-20261204}
native=$cache/native-b12721
runtime=$project/cache/vlm-20261125/runtime/llama-b12721
cuda_libs=$(cat "$project/cache/vlm-20261125/runtime-cudart.txt")
python=${EMBEDDINGS_PYTHON:-$HOME/registration/pTVreg/.venv/bin/python}
export CUDA_VISIBLE_DEVICES=
export UV_CACHE_DIR="$native/uv-cache"
mkdir -p "$native/include"
cd "$root"

version=$(LD_LIBRARY_PATH="$cuda_libs" "$runtime/llama-server" --version 2>&1)
[[ $version == *"build 12721, commit 79c69f4b0"* ]]
if [[ ! -x $native/.venv/bin/python ]]; then
    uv venv --python "$python" "$native/.venv"
fi
python=$native/.venv/bin/python
uv pip compile --python "$python" --generate-hashes scripts/requirements-embeddings.txt \
    -o "$native/requirements.txt" > "$native/requirements-compile.log"
uv pip sync --python "$python" --require-hashes "$native/requirements.txt"
uv pip check --python "$python"

for path in include/llama.h ggml/include/{ggml,ggml-alloc,ggml-backend,ggml-cpu,ggml-opt,gguf}.h tools/mtmd/mtmd.h; do
    header="$native/include/${path##*/}"
    curl -fsSL --retry 2 --max-time 25 "https://raw.githubusercontent.com/ggml-org/llama.cpp/79c69f4b0/$path" \
        -o "$header.tmp"
    mv "$header.tmp" "$header"
done
(cd "$native/include" && sha256sum ./*.h > "$native/headers.sha256")
g++ -std=c++17 -O2 -Wall -Wextra -Wl,-z,defs -Wl,-rpath,"$runtime" -fPIC -shared \
    -I"$native/include" scripts/embedding_mtmd.cpp -L"$runtime" \
    -lmtmd -lllama -lggml -lggml-base -o "$native/qwen_vision.so.tmp"

read -r projector_hash text_hash < <("$python" -c \
    'from scripts.embedding_encoder import PROJECTOR_SHA256, TEXT_GGUF_SHA256; print(PROJECTOR_SHA256, TEXT_GGUF_SHA256)')
blob=https://registry.ollama.ai/v2/library/qwen3.8/blobs/sha256:
projector=$cache/qwen3.8-27b-projector.gguf
if [[ ! -f $projector ]]; then
    curl -fsSL --retry 2 --max-time 600 --max-filesize 931146016 "$blob$projector_hash" -o "$projector.tmp"
    printf '%s  %s\n' "$projector_hash" "$projector.tmp" | sha256sum -c -
    mv "$projector.tmp" "$projector"
fi
printf '%s  %s\n' "$projector_hash" "$projector" | sha256sum -c -
prefix=$native/qwen-vocab-prefix.gguf
if [[ ! -f $prefix && ! -f $native/qwen-vocab.gguf ]]; then
    curl -fsSL --retry 2 --max-time 90 --range 0-25165823 --max-filesize 25165824 \
        "$blob$text_hash" -o "$prefix.tmp"
    mv "$prefix.tmp" "$prefix"
fi

"$python" - "$native" "$runtime" "$cuda_libs" <<'PY'
import ctypes as ct
import os
import sys
from pathlib import Path

from common import read_json, sha256, write_json
from scripts.embedding_encoder import VOCAB_PREFIX_SHA256, VOCAB_SHA256, prepare_model_assets

native, runtime, cuda_libs = map(Path, sys.argv[1:])
library = native / "qwen_vision.so"
staged_library = native / "qwen_vision.so.tmp"
vocab = native / "qwen-vocab.gguf"
if not vocab.is_file():
    prefix = native / "qwen-vocab-prefix.gguf"
    if sha256(prefix) != VOCAB_PREFIX_SHA256:
        raise SystemExit("Préfixe de vocabulaire Qwen modifié")
    lib = ct.CDLL(str(staged_library))
    lib.embedding_extract_vocabulary.argtypes = [ct.c_char_p, ct.c_char_p]
    lib.embedding_extract_vocabulary.restype = ct.c_bool
    staged_vocab = vocab.with_suffix(".tmp")
    if not lib.embedding_extract_vocabulary(os.fsencode(prefix), os.fsencode(staged_vocab)):
        raise SystemExit("Extraction du vocabulaire impossible")
    if sha256(staged_vocab) != VOCAB_SHA256:
        raise SystemExit("Vocabulaire généré différent du vocabulaire figé")
    staged_vocab.replace(vocab)
    prefix.unlink()
if sha256(vocab) != VOCAB_SHA256:
    raise SystemExit("Vocabulaire Qwen modifié")
files = [vocab, *(runtime / f for f in (
    "libmtmd.so", "libllama.so", "libggml.so", "libggml-base.so", "libggml-cpu-zen4.so", "libggml-cuda.so",
)), *(cuda_libs / f for f in ("libcudart.so.12", "libcublas.so.12", "libcublasLt.so.12"))]
hashes = {path.name: sha256(path) for path in files}
hashes[library.name] = sha256(staged_library)
staged_library.replace(library)
write_json(native / "runtime.json", dict(
    path=str(runtime), cuda_libs=str(cuda_libs), sha256=hashes,
    binding_source_sha256=sha256("scripts/embedding_mtmd.cpp"), vocab_prefix_sha256=VOCAB_PREFIX_SHA256,
    requirements_sha256=sha256(native / "requirements.txt"),
))
project = Path(os.getenv("LATIM_PROJECT_DIR", Path.home() / "projets/groupe32")).expanduser()
inventory = read_json(project / "runs/benchmark-ptvreg-20261126/exploratory/run.json")["inventory"]
prepare_model_assets(native, project / "cache/vlm-20261125", inventory)
PY
