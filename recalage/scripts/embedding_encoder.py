"""Accès aux jetons visuels projetés des modèles du benchmark pTVreg."""

import ctypes as ct
import os
from pathlib import Path

import numpy as np

from common import read_json, sha256, write_json

ALIAS = "qwen3.8:27b"
PROJECTOR_SHA256 = "ac3714bfdddeca31351f2752bf1a63f266f4df87c0b68c895e44945ca704448e"
TEXT_GGUF_SHA256 = "f5f1dd8920d417aac2718b0bda3403da274301efdd6760b4f0f4b864ff2ad57d"
VOCAB_PREFIX_SHA256 = "a35ce60fb76f44d83625afabf530076dc292549fb44ad26cba8333d83aed8790"
VOCAB_SHA256 = "e96bb29dc05431eaaa4de3aa99e91f2834d483b19efbcb0e134a191561f3d155"
JUDGE_DIGEST = "22130167c4c20e20c7b71454612966ca8e8171e9b3cc8ab6ce8aa6cbfec79643"
RUNTIME_VERSION = "b12721"
SIDE = 512
VISUAL_SHAPES = {
    "qwen": (16, 16, 5120),
    "gemma": (11, 11, 5376),
    "minicpm": (8, 8, 2048),
    "nemotron": (16, 16, 2688),
    "tencent": (16, 16, 2048),
    "muse": (19, 19, 6656),
    "qwen4": (16, 16, 2048),
}


def judge_assets(inventory):
    files = {f["name"]: f for f in inventory["manifest"]["files"]}
    return {name: files[inventory[name]]["sha256"] for name in ("weight", "projection")}


def prepare_model_assets(native, source, inventory):
    """Réutilise les projecteurs du benchmark et ne copie que les vocabulaires."""
    api = ct.CDLL(str(native / "qwen_vision.so"))
    api.embedding_extract_vocabulary.argtypes = [ct.c_char_p, ct.c_char_p]
    api.embedding_extract_vocabulary.restype = ct.c_bool
    metadata = {}
    for model in VISUAL_SHAPES:
        if model in {"qwen", "qwen4"}:
            continue
        entry = inventory[model]
        folder = source / entry["alias"]
        projector = (folder / entry["projection"]).resolve(strict=True)
        weight = (folder / entry["weight"]).resolve(strict=True)
        files = {f["name"]: f for f in entry["manifest"]["files"]}
        hashes = judge_assets(entry)
        if (weight.stat().st_size != files[weight.name]["size"]
                or sha256(projector) != hashes["projection"]):
            raise ValueError(f"Fichiers du benchmark incompatibles pour {model}")
        vocab = native / f"{model}-vocab.gguf"
        temporary = vocab.with_suffix(".tmp")
        if not api.embedding_extract_vocabulary(os.fsencode(weight), os.fsencode(temporary)):
            raise RuntimeError(f"Extraction du vocabulaire impossible pour {model}")
        temporary.replace(vocab)
        metadata[model] = dict(alias=entry["alias"], projector_file=str(projector),
                               vocab_file=vocab.name, vocab_sha256=sha256(vocab), judge_assets=hashes)
    write_json(native / "visual-models.json", dict(sorted(metadata.items())))


class VisualEncoder:
    def __init__(self, model_dir, device, threads=4, model="qwen", *, instrumented_library=None):
        if device not in ("cpu", "cuda") or threads < 1:
            raise ValueError("Backend ou nombre de threads invalide")
        self.shape = VISUAL_SHAPES[model]
        model_dir = Path(model_dir).resolve(strict=True)
        runtime_version = "b12973" if model == "qwen4" else RUNTIME_VERSION
        native = model_dir / f"native-{runtime_version}"
        station = read_json(native / "runtime.json")
        runtime = Path(station["path"]).resolve(strict=True)
        library = native / "qwen_vision.so"
        if model == "qwen":
            projector = model_dir / "qwen3.8-27b-projector.gguf"
            vocab = native / "qwen-vocab.gguf"
            asset = dict(judge_digest=JUDGE_DIGEST, text_blob_sha256=TEXT_GGUF_SHA256)
            expected_projector, expected_vocab = PROJECTOR_SHA256, VOCAB_SHA256
            alias = ALIAS
        else:
            config = read_json(native / "visual-models.json")[model]
            projector = Path(config["projector_file"])
            vocab = native / config["vocab_file"]
            asset = dict(judge_assets=config["judge_assets"])
            expected_projector, expected_vocab = config["judge_assets"]["projection"], config["vocab_sha256"]
            alias = config["alias"]
        files = [library, projector, vocab, runtime / "libmtmd.so", runtime / "libllama.so",
                 runtime / "libggml.so", runtime / "libggml-base.so", runtime / "libggml-cpu-zen4.so"]
        if device == "cuda":
            files.append(runtime / "libggml-cuda.so")
            cuda = Path(station["cuda_libs"])
            files.extend(cuda / name for name in ("libcudart.so.12", "libcublas.so.12", "libcublasLt.so.12"))
        hashes = {path.name: sha256(path) for path in files}
        if hashes[projector.name] != expected_projector or hashes[vocab.name] != expected_vocab:
            raise ValueError("Le projecteur ou le vocabulaire ne correspond pas au benchmark")
        if model == "qwen" and station["vocab_prefix_sha256"] != VOCAB_PREFIX_SHA256:
            raise ValueError("Le préfixe du vocabulaire Qwen diffère du benchmark")
        if any(station["sha256"].get(name) != value for name, value in hashes.items()
               if name not in {projector.name, vocab.name}):
            raise ValueError("Installation native modifiée depuis sa vérification")
        if station["binding_source_sha256"] != sha256(Path(__file__).with_name("embedding_mtmd.cpp")):
            raise ValueError("Recompiler la bibliothèque native depuis cette release")
        if station["requirements_sha256"] != sha256(native / "requirements.txt"):
            raise ValueError("Le verrou des dépendances Python a changé")

        self.api = ct.CDLL(str(instrumented_library or library))
        self.api.embedding_open.argtypes = [ct.c_char_p] * 3 + [ct.c_bool, ct.c_int, ct.c_char_p, ct.c_size_t]
        self.api.embedding_open.restype = ct.c_void_p
        self.api.embedding_close.argtypes = [ct.c_void_p]
        self.api.embedding_close.restype = None
        self.api.embedding_encode.argtypes = [ct.c_void_p, ct.c_void_p, ct.c_size_t, ct.c_uint32,
                                              ct.c_uint32, ct.c_size_t, ct.c_void_p, ct.c_char_p, ct.c_size_t]
        self.api.embedding_encode.restype = ct.c_int
        error = ct.create_string_buffer(1024)
        self.handle = self.api.embedding_open(os.fsencode(projector), os.fsencode(vocab),
                                              os.fsencode(runtime), device == "cuda", threads,
                                              error, len(error))
        if not self.handle:
            raise RuntimeError(error.value.decode("utf-8", errors="replace"))
        self.native_calls = 0
        self.provenance = dict(model=model, alias=alias, **asset,
                               text_load="vocabulary only",
                               runtime=f"llama.cpp {runtime_version} ({'59b716523' if model=='qwen4' else '79c69f4b0'})",
                               requirements_sha256=station["requirements_sha256"],
                               device=device, threads=threads, sha256=hashes, layer="post-projector",
                               spatial_scope="overview only" if model == "minicpm" else "full panel",
                               output_dtype="float32", shape=list(self.shape), layout="row, column, channel",
                               input_size=[SIDE, SIDE], flash_attention="auto",
                               judge_runtime_equivalence="same projector bytes; activation agreement unmeasured")

    def encode(self, images):
        if self.handle is None or not images or any(im.mode != "RGB" or im.size != (SIDE, SIDE) for im in images):
            raise ValueError("Le projecteur exige un lot non vide de panneaux RGB 512 × 512")
        pixels = np.stack([np.asarray(image) for image in images])
        grid, _, dims = self.shape
        output = np.empty((len(images), *self.shape), dtype=np.float32)
        error = ct.create_string_buffer(1024)
        calls = self.api.embedding_encode(self.handle, pixels.ctypes.data, len(images), SIDE, grid,
                                           dims, output.ctypes.data, error, len(error))
        if calls < 1:
            raise RuntimeError(error.value.decode("utf-8", errors="replace"))
        self.native_calls += calls
        return output

    def close(self):
        if self.handle:
            self.api.embedding_close(self.handle)
            self.handle = None

    def __enter__(self):
        return self

    def __exit__(self, *_):
        self.close()
