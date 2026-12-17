// Le pont existant conserve le chargement du vocabulaire et du projecteur.
#include "../embedding_mtmd.cpp"

#include <array>
#include <chrono>

extern "C" size_t latim_view_count(const mtmd_input_chunk *);
extern "C" const float * latim_view(const mtmd_context *, const mtmd_input_chunk *, size_t, int *);
extern "C" void latim_set_capture(ggml_backend_sched_eval_callback, void *);
extern "C" int latim_current_graph();

namespace {
using Clock = std::chrono::steady_clock;

struct Record {
    std::string name;
    int view = -1;
    std::array<int64_t, 4> shape{};
    std::vector<float> data;
};

struct Trace {
    std::vector<Record> records;
    std::vector<std::array<int, 13>> views;
    std::string error;
    double preprocessing = 0;
    double graph = 0;
    double copy = 0;
};

double seconds(Clock::time_point from) {
    return std::chrono::duration<double>(Clock::now() - from).count();
}

bool capture(ggml_tensor * t, bool ask, void * context) {
    if (ask) {
        // ggml can create suffixed views such as "(reshaped)" of our nodes.
        return std::strncmp(t->name, "latim_", 6) == 0 && !std::strchr(t->name, ' ');
    }
    auto& trace = *static_cast<Trace *>(context);
    auto start = Clock::now();
    try {
        require(ggml_is_contiguous(t), "Tenseur instrumenté non contigu");
        auto& row = trace.records.emplace_back();
        row.name = t->name + 6;
        row.view = latim_current_graph();
        std::copy_n(t->ne, 4, row.shape.begin());
        const auto n = ggml_nelements(t);
        row.data.resize(n);
        if (t->type == GGML_TYPE_F32) {
            ggml_backend_tensor_get(t, row.data.data(), 0, ggml_nbytes(t));
        } else if (t->type == GGML_TYPE_F16) {
            std::vector<ggml_fp16_t> bits(n);
            ggml_backend_tensor_get(t, bits.data(), 0, ggml_nbytes(t));
            ggml_fp16_to_fp32_row(bits.data(), row.data.data(), n);
        } else if (t->type == GGML_TYPE_BF16) {
            std::vector<ggml_bf16_t> bits(n);
            ggml_backend_tensor_get(t, bits.data(), 0, ggml_nbytes(t));
            ggml_bf16_to_fp32_row(bits.data(), row.data.data(), n);
        } else {
            throw std::runtime_error("Dtype de trace spatiale non pris en charge");
        }
        trace.copy += seconds(start);
        return true;
    } catch (const std::exception& e) {
        trace.error = e.what();
        return false;
    }
}

struct CaptureScope {
    CaptureScope(Trace * trace, bool enabled) {
        latim_set_capture(enabled ? capture : nullptr, trace);
    }
    ~CaptureScope() {
        latim_set_capture(nullptr, nullptr);
    }
};
} // namespace

extern "C" Trace* latim_extract(Encoder* encoder, const uint8_t* rgb, uint32_t width,
                                uint32_t height, bool layers, char* error, size_t error_size) {
    try {
        require(encoder && rgb && width && height, "Panneau absent");
        auto* ctx = encoder->vision.get();
        auto result = std::make_unique<Trace>();
        auto tick = Clock::now();
        mtmd::bitmap image(width, height, rgb);
        const mtmd_input_part part{nullptr, image.ptr.get()};
        const auto* part_ptr = &part;
        mtmd::input_chunks_ptr chunks(mtmd_input_chunks_init());
        require(mtmd_tokenize_from_parts(ctx, chunks.get(), &part_ptr, 1, false) == 0,
                "Prétraitement visuel échoué");
        result->preprocessing = seconds(tick);

        CaptureScope scope(result.get(), layers);
        for (size_t j = 0; j < mtmd_input_chunks_size(chunks.get()); ++j) {
            const auto* chunk = mtmd_input_chunks_get(chunks.get(), j);
            if (mtmd_input_chunk_get_type(chunk) != MTMD_INPUT_CHUNK_TYPE_IMAGE) {
                continue;
            }
            const size_t start_view = result->views.size();
            const size_t count = latim_view_count(chunk);
            const size_t tokens = mtmd_input_chunk_get_n_tokens(chunk);
            size_t view_total = 0;
            for (size_t k = 0; k < count; ++k) {
                auto& view = result->views.emplace_back();
                const auto* pixels = latim_view(ctx, chunk, k, view.data());
                require(pixels && view[0] > 0 && view[1] > 0 && view[7] > view[8], "Vue mtmd invalide");
                view_total += view[7];
                auto& row = result->records.emplace_back();
                row.name = "input_processed";
                row.view = start_view + k;
                row.shape = {3, view[0], view[1], 1};
                row.data.assign(pixels, pixels + size_t(3) * view[0] * view[1]);
            }

            mtmd::batch_ptr batch(mtmd_batch_init(ctx));
            require(mtmd_batch_add_chunk(batch.get(), chunk) == 0, "Lot visuel invalide");
            tick = Clock::now();
            const auto status = mtmd_batch_encode(batch.get());
            if (!result->error.empty()) {
                throw std::runtime_error(result->error);
            }
            require(status == 0, "Graphe de vision interrompu");
            result->graph += seconds(tick);
            const auto* projected = mtmd_batch_get_output_embd(batch.get(), chunk);
            require(projected, "Sortie visuelle absente");

            size_t offset = 0;
            if (view_total == tokens) {
                for (size_t k = 0; k < count; ++k) {
                    const auto& view = result->views[start_view + k];
                    const size_t spatial = view[7] - view[8];
                    auto& row = result->records.emplace_back();
                    row.name = "llm_visual_input";
                    row.view = start_view + k;
                    row.shape = {int64_t(encoder->dimensions), int64_t(spatial), 1, 1};
                    row.data.assign(projected + offset, projected + offset + spatial * encoder->dimensions);
                    offset += size_t(view[7]) * encoder->dimensions;
                }
            } else {
                // Preserve the actual output, without inventing image positions.
                auto& row = result->records.emplace_back();
                row.name = "llm_visual_raw_unmapped";
                row.shape = {int64_t(encoder->dimensions), int64_t(tokens), 1, 1};
                row.data.assign(projected, projected + tokens * encoder->dimensions);
            }
        }
        require(!result->views.empty(), "Le panneau ne contient aucune vue visuelle");
        return result.release();
    } catch (const std::exception& e) {
        std::snprintf(error, error_size, "%s", e.what());
        return nullptr;
    }
}

extern "C" size_t latim_count(const Trace* trace) { return trace->records.size(); }
extern "C" size_t latim_n_views(const Trace* trace) { return trace->views.size(); }
extern "C" const int* latim_info(const Trace* trace, size_t i) { return trace->views.at(i).data(); }
extern "C" const float* latim_values(const Trace* trace, size_t i, const char** name,
                                     int* view, int64_t* shape) {
    const auto& row = trace->records.at(i);
    *name = row.name.c_str();
    *view = row.view;
    std::copy(row.shape.begin(), row.shape.end(), shape);
    return row.data.data();
}
extern "C" void latim_times(const Trace* trace, double* times) {
    times[0] = trace->preprocessing;
    times[1] = trace->graph;
    times[2] = trace->copy;
}
extern "C" void latim_release(Trace* trace) { delete trace; }
