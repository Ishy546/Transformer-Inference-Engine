#pragma once

#include <string>
#include <vector>

#include "safetensors.hpp"

struct ModelConfig {
    int vocab_size = 256;
    int dim = 128;
    int n_layers = 4;
    int n_heads = 4;
    int hidden_dim = 384;
    int max_seq_len = 256;
    float norm_eps = 1e-5f;
    float rope_theta = 10000.0f;

    int head_dim() const { return dim / n_heads; }
    void validate() const;
    static ModelConfig from_metadata(const std::map<std::string, std::string>& meta);
    std::map<std::string, std::string> to_metadata() const;
};

// Per-layer key/value cache: [n_layers][max_seq_len][dim] for K and V.
class KVCache {
public:
    KVCache(const ModelConfig& cfg, int max_seq_len = -1);

    float* k(int layer) { return k_.data() + static_cast<size_t>(layer) * layer_stride_; }
    float* v(int layer) { return v_.data() + static_cast<size_t>(layer) * layer_stride_; }
    int capacity() const { return max_seq_len_; }
    int length() const { return length_; }
    void set_length(int n) { length_ = n; }
    void clear() { length_ = 0; }
    size_t bytes() const { return (k_.size() + v_.size()) * sizeof(float); }

private:
    int max_seq_len_;
    size_t layer_stride_;
    int length_ = 0;
    std::vector<float> k_, v_;
};

class Transformer {
public:
    explicit Transformer(const std::string& safetensors_path);
    explicit Transformer(SafeTensorsFile weights);

    const ModelConfig& config() const { return cfg_; }

    // Run `tokens` at positions [start_pos, start_pos + T), writing their K/V into the cache.
    // Returns logits for the last position ([vocab]) or for every position ([T, vocab]).
    std::vector<float> forward(const std::vector<int>& tokens, int start_pos, KVCache& cache,
                               bool all_logits = false) const;

    size_t num_parameters() const;

private:
    struct Layer {
        const float *attn_norm, *wq, *wk, *wv, *wo;
        const float *ffn_norm, *w1, *w2, *w3;
    };

    void bind_weights();
    const float* weight(const std::string& name, std::vector<size_t> shape) const;

    SafeTensorsFile file_;
    ModelConfig cfg_;
    const float* tok_embeddings_ = nullptr;
    const float* final_norm_ = nullptr;
    const float* output_ = nullptr;
    std::vector<Layer> layers_;
};
