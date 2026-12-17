// Vision-only binding for the b12721 llama.cpp C API. The text GGUF is opened in vocab-only mode.
#include "mtmd.h"

#include <algorithm>
#include <cstdio>
#include <cstring>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

namespace {
struct Encoder {
    std::unique_ptr<llama_model, decltype(&llama_model_free)> vocab{nullptr, llama_model_free};
    mtmd::context_ptr vision;
    size_t dimensions = 0;
    std::string projector;
};

void quiet_log(ggml_log_level level, const char* message, void*) {
    if (level >= GGML_LOG_LEVEL_WARN && level != GGML_LOG_LEVEL_CONT) {
        std::fputs(message, stderr);
    }
}

void require(bool condition, const char* error) {
    if (!condition) {
        throw std::runtime_error(error);
    }
}

void check_grid(const Encoder& encoder, const mtmd_input_chunk* chunk, size_t grid) {
    const auto* tokens = mtmd_input_chunk_get_tokens_image(chunk);
    const size_t count = mtmd_input_chunk_get_n_tokens(chunk);
    const size_t spatial = grid * grid;
    const auto position = [tokens](size_t k) {
        return mtmd_image_tokens_get_decoder_pos(tokens, 1, k);
    };
    if (encoder.projector == "minicpmv4_7") {
        // The canvas starts with an overview covering the whole image.
        // Tile and separator tokens follow it and do not belong to this grid.
        require(count > spatial, "Vue d'ensemble MiniCPM absente");
        const auto first = position(0);
        for (size_t k = 0; k < spatial; ++k) {
            const auto pos = position(k);
            const size_t x = k % grid;
            const size_t y = k / grid;
            require(pos.t == first.t && pos.x == position(x).x && pos.y == position(y * grid).y
                    && (!x || pos.x > position(k - 1).x)
                    && (!y || pos.y > position(k - grid).y),
                    "Ordre de la vue d'ensemble MiniCPM inattendu");
        }
        require(position(spatial).t != first.t, "La vue d'ensemble MiniCPM a une autre taille");
        return;
    }

    require(count == spatial, "Nombre de jetons spatiaux inattendu");
    if (mtmd_decode_use_mrope(encoder.vision.get())) {
        const auto first = position(0);
        for (size_t k = 0; k < spatial; ++k) {
            const auto pos = position(k);
            require(pos.t == first.t && pos.x == first.x + k % grid && pos.y == first.y + k / grid,
                    "Ordre 2D des jetons inattendu");
        }
        return;
    }

    // These graphs flatten their square projected grids by row in b12721.
    const auto& type = encoder.projector;
    require(type == "gemma4v" || type == "gemma4uv" || type == "nemotron_v2_vl"
            || type == "nemotron_omni" || type == "muse-glimmer",
            "Ordre spatial non vérifié pour ce projecteur");
    const auto last = position(spatial - 1);
    require(last.x == spatial && last.y == spatial && last.t == spatial,
            "Positions du projecteur linéaire inattendues");
}
} // namespace

extern "C" bool embedding_extract_vocabulary(const char* prefix, const char* output) {
    std::unique_ptr<gguf_context, decltype(&gguf_free)> source(
        gguf_init_from_file(prefix, {true, nullptr}), gguf_free);
    if (!source) {
        return false;
    }
    std::unique_ptr<gguf_context, decltype(&gguf_free)> vocab(gguf_init_empty(), gguf_free);
    gguf_set_kv(vocab.get(), source.get());
    return gguf_write_to_file(vocab.get(), output, true);
}

extern "C" Encoder* embedding_open(const char* projector, const char* vocab, const char* runtime,
                                    bool cuda, int threads, char* error, size_t error_size) {
    try {
        ggml_log_set(quiet_log, nullptr);
        llama_log_set(quiet_log, nullptr);
        mtmd_log_set(quiet_log, nullptr);
        const std::string base = std::string(runtime) + "/";
        require(ggml_backend_load((base + "libggml-cpu-zen4.so").c_str()), "Backend CPU absent");
        auto vision_params = mtmd_context_params_default();
        vision_params.use_gpu = cuda;
        vision_params.n_threads = threads;
        vision_params.print_timings = false;
        vision_params.warmup = false;
        if (cuda) {
            require(ggml_backend_load((base + "libggml-cuda.so").c_str()), "Backend CUDA absent");
            vision_params.device = ggml_backend_dev_by_name("CUDA0");
            require(vision_params.device && ggml_backend_dev_type(vision_params.device) ==
                    GGML_BACKEND_DEVICE_TYPE_GPU, "CUDA0 indisponible");
        }

        std::unique_ptr<gguf_context, decltype(&gguf_free)> header(
            gguf_init_from_file(projector, {true, nullptr}), gguf_free);
        require(header != nullptr, "En-tête GGUF illisible");
        const auto key = gguf_find_key(header.get(), "clip.vision.projection_dim");
        require(key >= 0 && gguf_get_kv_type(header.get(), key) == GGUF_TYPE_UINT32,
                "Dimension du projecteur absente");
        auto encoder = std::make_unique<Encoder>();
        encoder->dimensions = gguf_get_val_u32(header.get(), key);
        auto type = gguf_find_key(header.get(), "clip.vision.projector_type");
        if (type < 0) {
            type = gguf_find_key(header.get(), "clip.projector_type");
        }
        require(type >= 0 && gguf_get_kv_type(header.get(), type) == GGUF_TYPE_STRING,
                "Type du projecteur absent");
        encoder->projector = gguf_get_val_str(header.get(), type);

        auto vocab_params = llama_model_default_params();
        vocab_params.vocab_only = true;
        vocab_params.n_gpu_layers = 0;
        ggml_backend_dev_t cpu_only[] = {nullptr};
        vocab_params.devices = cpu_only;
        encoder->vocab.reset(llama_model_load_from_file(vocab, vocab_params));
        require(encoder->vocab != nullptr, "Vocabulaire GGUF illisible");
        encoder->vision.reset(mtmd_init_from_file(projector, encoder->vocab.get(), vision_params));
        require(encoder->vision && mtmd_support_vision(encoder->vision.get()), "Projecteur incompatible");
        return encoder.release();
    } catch (const std::exception& e) {
        std::snprintf(error, error_size, "%s", e.what());
        return nullptr;
    }
}

extern "C" void embedding_close(Encoder* encoder) {
    delete encoder;
}

extern "C" int embedding_encode(Encoder* encoder, const uint8_t* rgb, size_t count,
                                uint32_t side, uint32_t grid, size_t dimensions, float* output,
                                char* error, size_t error_size) {
    try {
        require(encoder && dimensions == encoder->dimensions, "Dimension de projection inattendue");
        auto* ctx = encoder->vision.get();
        const size_t pixels = size_t(side) * side * 3;
        const size_t stride = size_t(grid) * grid * dimensions;
        std::vector<mtmd::input_chunks_ptr> storage;
        std::vector<const mtmd_input_chunk*> images;
        for (size_t i = 0; i < count; ++i) {
            // Separate bitmaps prevent the engine from merging slices as video frames.
            mtmd::bitmap image(side, side, rgb + i * pixels);
            const mtmd_input_part part{nullptr, image.ptr.get()};
            const auto* part_ptr = &part;
            auto& chunks = storage.emplace_back(mtmd_input_chunks_init());
            require(mtmd_tokenize_from_parts(ctx, chunks.get(), &part_ptr, 1, false) == 0,
                    "Prétraitement visuel échoué");
            const size_t before = images.size();
            for (size_t j = 0; j < mtmd_input_chunks_size(chunks.get()); ++j) {
                const auto* chunk = mtmd_input_chunks_get(chunks.get(), j);
                if (mtmd_input_chunk_get_type(chunk) == MTMD_INPUT_CHUNK_TYPE_IMAGE) {
                    check_grid(*encoder, chunk, grid);
                    images.push_back(chunk);
                }
            }
            require(images.size() == before + 1, "Un panneau doit produire exactement une grille");
        }

        int calls = 0;
        for (size_t begin = 0; begin < images.size(); ++calls) {
            mtmd::batch_ptr batch(mtmd_batch_init(ctx));
            size_t end = begin;
            for (; end < images.size(); ++end) {
                const auto status = mtmd_batch_add_chunk(batch.get(), images[end]);
                require(status != 1, "Préparation du lot visuel échouée");
                if (status != 0) {
                    break; // mtmd may restrict the batch to one image for this projector.
                }
            }
            require(end > begin && mtmd_batch_encode(batch.get()) == 0, "Encodage visuel échoué");
            for (size_t i = begin; i < end; ++i) {
                const auto* data = mtmd_batch_get_output_embd(batch.get(), images[i]);
                require(data != nullptr, "Sortie du projecteur absente");
                std::copy_n(data, stride, output + i * stride);
            }
            begin = end;
        }
        return calls;
    } catch (const std::exception& e) {
        std::snprintf(error, error_size, "%s", e.what());
        return -1;
    }
}
