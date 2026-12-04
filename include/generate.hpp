#pragma once

#include <cstdint>
#include <functional>
#include <random>
#include <string>
#include <vector>

#include "model.hpp"

// Byte-level tokenizer: token id == byte value (vocab 256). Lossless for any UTF-8 text.
struct ByteTokenizer {
    static std::vector<int> encode(const std::string& text) {
        std::vector<int> ids;
        ids.reserve(text.size());
        for (unsigned char c : text) ids.push_back(static_cast<int>(c));
        return ids;
    }
    static std::string decode(const std::vector<int>& ids) {
        std::string s;
        s.reserve(ids.size());
        for (int id : ids) s.push_back(static_cast<char>(id & 0xFF));
        return s;
    }
};

struct SamplerConfig {
    float temperature = 0.8f;  // <= 0 means greedy
    int top_k = 40;            // <= 0 disables
    float top_p = 1.0f;        // >= 1 disables
    uint64_t seed = 42;
};

class Sampler {
public:
    explicit Sampler(SamplerConfig cfg) : cfg_(cfg), rng_(cfg.seed) {}
    int sample(const float* logits, int n);
    static int argmax(const float* logits, int n);

private:
    SamplerConfig cfg_;
    std::mt19937_64 rng_;
};

struct GenerationStats {
    int prompt_tokens = 0;
    int generated_tokens = 0;
    int decode_steps = 0;  // forward passes after the prefill
    double prefill_ms = 0.0;
    double decode_ms = 0.0;
    double decode_tokens_per_s() const {
        return decode_ms > 0 ? decode_steps / (decode_ms / 1000.0) : 0.0;
    }
};

// Autoregressive generation. With use_kv_cache=false, every step re-runs the full
// sequence (the naive baseline that KV caching avoids). Returns only the new tokens.
std::vector<int> generate(const Transformer& model, KVCache& cache, const std::vector<int>& prompt,
                          int max_new_tokens, Sampler& sampler, bool use_kv_cache = true,
                          GenerationStats* stats = nullptr,
                          const std::function<void(int)>& on_token = nullptr);
