#pragma once

#include <cstdint>
#include <memory>
#include <string>
#include <unordered_map>

#include "ggml-backend.h"
#include "ggml.h"
#include "model-file.h"

namespace drama3 {

/**
 * Runtime LoRA adapter for Drama 3's AudioDecoder (`ad.shared.*` and `ad.layer.*` matrices).
 *
 * Strictly verifies `adapter_meta.json` and `adapter_model.safetensors` against the loaded
 * GGUF `ModelFile` (schema_version, codec_sha256, base_gguf_bytes, tensor names, and shapes)
 * and loads F32 low-rank matrices A ([in, rank]) and B ([rank, out]) onto `backend` so
 * AudioDecoder computes `W x + scale * (B (A x))` without modifying the base GGUF file.
 */
class LoraAdapter {
public:
    struct Pair {
        ggml_tensor * a = nullptr;  // ne = [in_features, rank], F32
        ggml_tensor * b = nullptr;  // ne = [rank, out_features], F32
    };

    LoraAdapter(const std::string & adapter_dir, const ModelFile & model, ggml_backend_t backend);
    ~LoraAdapter();
    LoraAdapter(const LoraAdapter &) = delete;
    LoraAdapter & operator=(const LoraAdapter &) = delete;

    int rank() const { return rank_; }
    float alpha() const { return alpha_; }
    float scale() const { return scale_; }
    size_t tensor_count() const { return pairs_.size(); }
    const std::string & dir() const { return dir_; }

    /** Returns the LoRA pair for `tensor_name`, or nullptr if not adapted. */
    const Pair * find(const std::string & tensor_name) const;

    /** Computes `W x + scale * B (A x)` when `tensor_name` has a LoRA pair, else `W x`. */
    ggml_tensor * apply_mul_mat(ggml_context * c, const std::string & tensor_name, ggml_tensor * w, ggml_tensor * x,
                                bool f32_activations = false) const;

private:
    std::string dir_;
    int rank_ = 0;
    float alpha_ = 0.0f;
    float scale_ = 0.0f;
    std::unique_ptr<ggml_context, decltype(&ggml_free)> ctx_{nullptr, ggml_free};
    std::unique_ptr<ggml_backend_buffer, decltype(&ggml_backend_buffer_free)> buffer_{nullptr, ggml_backend_buffer_free};
    std::unordered_map<std::string, Pair> pairs_;
};

}  // namespace drama3
