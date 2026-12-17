"""Compile l'instrumentation mtmd du commit utilisé par la campagne."""

import argparse
import os
import subprocess
from pathlib import Path

REVISION = "79c69f4b0"
SOURCE_SHA256 = "1f34e0acf0d21db8284850813357e0140f9133a73eb6801439eda02fd35404e5"
QWEN4_SOURCE_SHA256 = "aa3a3654bae960f9f2fdddb8031ad5f10f688432685bf6046d2f0407ad581442"
HERE = Path(__file__).resolve().parent

TRACE_HOOK = """
// Hooks privés du benchmark, activés uniquement pendant une extraction.
static thread_local ggml_backend_sched_eval_callback latim_capture = nullptr;
static thread_local void * latim_capture_data = nullptr;
static thread_local int latim_graph_number = -1;

extern "C" bool latim_capture_enabled() { return latim_capture != nullptr; }
extern "C" int latim_current_graph() { return latim_graph_number; }
extern "C" void latim_set_capture(ggml_backend_sched_eval_callback callback, void * data) {
    latim_capture = callback;
    latim_capture_data = data;
    latim_graph_number = -1;
}
"""

GRAPH_METHODS = """
extern "C" bool latim_capture_enabled();

ggml_tensor * mtmd_graph::latim_trace(ggml_tensor * x, const char * name, int layer) const {
    if (!latim_capture_enabled()) { return x; }
    // A named contiguous node keeps the recorded shape explicit even if the
    // original tensor is renamed or used as a view later in the graph.
    x = ggml_cont(ctx0, x);
    cb(x, name, layer);
    return x;
}

ggml_tensor * mtmd_graph::latim_depth(ggml_tensor * x, int layer) const {
    if (layer + 1 == (n_layer + 3) / 4) {
        return latim_trace(x, "latim_depth_25", layer);
    }
    if (layer + 1 == (n_layer + 1) / 2) {
        return latim_trace(x, "latim_depth_50", layer);
    }
    if (layer + 1 == (3 * n_layer + 3) / 4) {
        return latim_trace(x, "latim_depth_75", layer);
    }
    return x;
}
"""

VIEW_ACCESS = """
// Inspect the exact mtmd preprocessed views and projected-token spans.
extern "C" size_t latim_view_count(const mtmd_input_chunk * chunk) {
    return chunk->tokens_image->batch_f32.entries.size();
}

extern "C" const float * latim_view(const mtmd_context * ctx, const mtmd_input_chunk * chunk,
                                    size_t index, int * info) {
    const auto & e = chunk->tokens_image->batch_f32.entries.at(index);
    const auto & m = ctx->ctx_v->model;
    const auto & h = m.hparams;
    const auto & tiling = chunk->tokens_image->batch_f32.entries.front().anyres;
    const int stage_patch = h.patch_size;
    info[0] = e.nx();
    info[1] = e.ny();
    info[2] = stage_patch;
    info[3] = h.n_merge;
    info[4] = int(h.image_resize_pad);
    info[5] = tiling.grid_x;
    info[6] = tiling.grid_y;
    info[7] = m.n_output_tokens(&e);
    info[8] = int(mtmd_suffix_rows(e.suffix_type).size());
    if (chunk->tokens_image->pos == MTMD_POS_TYPE_CANVAS) {
        const auto [w, v] = chunk->tokens_image->canvas_tile_grid(index);
        info[7] = int(w * v) + info[8];
        info[9] = int(w);
        info[10] = int(v);
        info[4] = int(PAD_NONE);
    } else {
        const int wx = m.n_output_tokens_x(&e);
        const int vy = m.n_output_tokens_y(&e);
        const int stride = stage_patch * h.n_merge;
        const bool rectangular = wx > 1 && vy > 1;
        info[9] = rectangular ? wx : (stride > 0 ? e.nx() / stride : 0);
        info[10] = rectangular ? vy : (stride > 0 ? e.ny() / stride : 0);
    }
    info[11] = int(PAD_NONE);
    info[12] = int(PAD_NEAREST);
    return e.get_ro_buf().data();
}
"""


def patch(path, pairs=(), suffix=""):
    source = path.read_text(encoding="utf-8")
    for before, after in pairs:
        if source.count(before) != 1:
            raise ValueError(f"Ancre unique attendue dans {path.name} pour {before!r}")
        source = source.replace(before, after)
    path.write_text(source + suffix, encoding="utf-8", newline="\n")


def instrument(src, qwen4=False):
    mtmd = src / "tools/mtmd"
    patch(mtmd / "mtmd-graph.h", [
        ("    void cb(ggml_tensor * cur0, const char * name, int il) const;",
         "    void cb(ggml_tensor * cur0, const char * name, int il) const;\n"
         "    ggml_tensor * latim_trace(ggml_tensor *, const char *, int = -1) const;\n"
         "    ggml_tensor * latim_depth(ggml_tensor *, int) const;"),
    ])
    graph_patches = [
        ("    // loop over layers\n    for (int il", '    inpL = latim_trace(inpL, "latim_stem");\n'
         "    // loop over layers\n    for (int il"),
        ("        inpL = cur;\n    }\n\n    if (model.audio_has_avgpool())",
         "        inpL = latim_depth(cur, il);\n    }\n\n    if (model.audio_has_avgpool())"),
        ("    // restore the batch dim\n", '    inpL = latim_trace(inpL, "latim_encoder_final");\n'
         "    // restore the batch dim\n"),
    ]
    patch(mtmd / "mtmd-graph.cpp", [] if qwen4 else graph_patches, suffix=GRAPH_METHODS)
    patch(mtmd / "mtmd-subcontext.cpp", [
        ("bool mtmd_subcontext::encode_batch(", TRACE_HOOK + "\nbool mtmd_subcontext::encode_batch("),
        ("    auto status = ggml_backend_sched_graph_compute(backends.sched.get(), gf);",
         "    if (latim_capture) { ++latim_graph_number; }\n"
         "    ggml_backend_sched_set_eval_callback(backends.sched.get(), latim_capture, latim_capture_data);\n"
         "    auto status = ggml_backend_sched_graph_compute(backends.sched.get(), gf);\n"
         "    ggml_backend_sched_set_eval_callback(backends.sched.get(), nullptr, nullptr);"),
    ])
    patch(mtmd / "mtmd.cpp", suffix=VIEW_ACCESS)
    models = mtmd / "models"
    patch(models / "qwen3vl.cpp", [
        ("    for (int il = 0; il < n_layer; il++) {",
         '    inpL = latim_trace(inpL, "latim_stem");\n    for (int il = 0; il < n_layer; il++) {'),
        ('        cb(cur, "layer_out", il);',
         '        cb(cur, "layer_out", il);\n        cur = latim_depth(cur, il);'),
        ("            if(!deepstack_features)", '            feat = latim_trace(feat, "latim_deepstack", il);\n'
         "            if(!deepstack_features)"),
        ("    ggml_tensor * embeddings = inpL;",
         '    ggml_tensor * embeddings = latim_trace(inpL, "latim_encoder_final");'),
        ("    embeddings = build_ffn(embeddings,",
         '    embeddings = latim_trace(embeddings, "latim_post_merge");\n    embeddings = build_ffn(embeddings,'),
        ("    if (deepstack_features) {", '    embeddings = latim_trace(embeddings, "latim_projector_main");\n'
         "    if (deepstack_features) {"),
    ])
    if qwen4:
        return
    patch(models / "minicpmv.cpp", [
        ("    auto build_vit_layers = ", '    inpL = latim_trace(inpL, "latim_stem");\n'
         "    auto build_vit_layers = "),
        ('            cb(input, "layer_out", il);', '            cb(input, "layer_out", il);\n'
         "            input = latim_depth(input, il);"),
        ('            cb(inpL, "vit_merger_ds_out", -1);', '            cb(inpL, "vit_merger_ds_out", -1);\n'
         '            inpL = latim_trace(inpL, "latim_internal_merge");'),
        ("    // Final Merger (DownsampleMLP)", '    inpL = latim_trace(inpL, "latim_encoder_final");\n'
         "    // Final Merger (DownsampleMLP)"),
        ('        cb(cur, "merger_normed", -1);', '        cb(cur, "merger_normed", -1);\n'
         '        cur = latim_trace(cur, "latim_post_merge");'),
    ])
    for name in ("nemotron-v2-vl", "nemotron-omni"):
        patch(models / f"{name}.cpp", [
            ("    cur = build_patch_merge_permute(cur, model.hparams.n_merge);",
             "    cur = build_patch_merge_permute(cur, model.hparams.n_merge);\n"
             '    cur = latim_trace(cur, "latim_post_merge");'),
        ])
    patch(models / "gemma4v.cpp", [
        ('        cb(cur, "pooled", -1);', '        cb(cur, "pooled", -1);\n'
         '        cur = latim_trace(cur, "latim_post_merge");'),
    ])
    patch(models / "muse-glimmer.cpp", [
        ('    cb(x, "encoder_out", -1);', '    cb(x, "encoder_out", -1);\n'
         '    x = latim_trace(x, "latim_post_merge");'),
    ])


def build(archive, work, runtime, jobs, qwen4=False):
    import tarfile
    from hashlib import file_digest

    with archive.open("rb") as stream:
        if file_digest(stream, "sha256").hexdigest() != (QWEN4_SOURCE_SHA256 if qwen4 else SOURCE_SHA256):
            raise ValueError("Archive llama.cpp différente du commit figé")
    if work.exists():
        raise FileExistsError("Choisir un nouveau répertoire de compilation")
    work.mkdir(parents=True)
    with tarfile.open(archive, "r:gz") as pkg:
        pkg.extractall(work, filter="data")
    (src,) = list(work.glob("llama.cpp-*"))
    instrument(src, qwen4)
    build_dir = work / "build"
    subprocess.run(["cmake", "-S", str(HERE), "-B", str(build_dir),
                    f"-DLLAMA_SOURCE={src}", f"-DLLAMA_RUNTIME={runtime}", "-DCMAKE_BUILD_TYPE=Release",
                    f"-DLATIM_BUILD_REFERENCE={'ON' if qwen4 else 'OFF'}"], check=True)
    targets = ["latim_vision", "latim_reference"] if qwen4 else ["latim_vision"]
    subprocess.run(["cmake", "--build", str(build_dir), "--target", *targets, "-j", str(jobs)], check=True)
    library = build_dir / "liblatim_vision.so"
    assert library.is_file()
    return library


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--archive", required=True, type=Path)
    cli.add_argument("--work", required=True, type=Path)
    cli.add_argument("--runtime", required=True, type=Path)
    cli.add_argument("--jobs", default=3, type=int)
    cli.add_argument("--qwen4", action="store_true", help="Instrumenter la version b12973 pour Qwen4")
    args = cli.parse_args()
    os.umask(0o077)
    print(build(args.archive.resolve(), args.work.resolve(), args.runtime.resolve(), args.jobs, args.qwen4))


if __name__ == "__main__":
    main()
