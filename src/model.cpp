#include "model.hpp"

#include <algorithm>
#include <stdexcept>

#include "ops.hpp"

// ---- ModelConfig --------------------------------------------------------------------

void ModelConfig::validate() const {
    if (vocab_size <= 0 || dim <= 0 || n_layers <= 0 || n_heads <= 0 || hidden_dim <= 0 ||
        max_seq_len <= 0)
        throw std::invalid_argument("ModelConfig: all sizes must be positive");
    if (dim % n_heads != 0) throw std::invalid_argument("ModelConfig: dim must be divisible by n_heads");
    if (head_dim() % 2 != 0) throw std::invalid_argument("ModelConfig: head_dim must be even for RoPE");
}

ModelConfig ModelConfig::from_metadata(const std::map<std::string, std::string>& meta) {
    auto get = [&](const char* key) -> const std::string& {
        auto it = meta.find(key);
        if (it == meta.end()) throw std::runtime_error(std::string("model metadata missing '") + key + "'");
        return it->second;
    };
    ModelConfig c;
    c.vocab_size = std::stoi(get("vocab_size"));
    c.dim = std::stoi(get("dim"));
    c.n_layers = std::stoi(get("n_layers"));
    c.n_heads = std::stoi(get("n_heads"));
    c.hidden_dim = std::stoi(get("hidden_dim"));
    c.max_seq_len = std::stoi(get("max_seq_len"));
    c.norm_eps = std::stof(get("norm_eps"));
    c.rope_theta = std::stof(get("rope_theta"));
    c.validate();
    return c;
}

std::map<std::string, std::string> ModelConfig::to_metadata() const {
    return {{"vocab_size", std::to_string(vocab_size)}, {"dim", std::to_string(dim)},
            {"n_layers", std::to_string(n_layers)},     {"n_heads", std::to_string(n_heads)},
            {"hidden_dim", std::to_string(hidden_dim)}, {"max_seq_len", std::to_string(max_seq_len)},
            {"norm_eps", std::to_string(norm_eps)},     {"rope_theta", std::to_string(rope_theta)}};
}

// ---- KVCache ------------------------------------------------------------------------

KVCache::KVCache(const ModelConfig& cfg, int max_seq_len)
    : max_seq_len_(max_seq_len > 0 ? max_seq_len : cfg.max_seq_len),
      layer_stride_(static_cast<size_t>(max_seq_len_) * cfg.dim),
      k_(layer_stride_ * cfg.n_layers, 0.0f),
      v_(layer_stride_ * cfg.n_layers, 0.0f) {}

// ---- Transformer --------------------------------------------------------------------

Transformer::Transformer(const std::string& path) : Transformer(load_safetensors(path)) {}

Transformer::Transformer(SafeTensorsFile weights) : file_(std::move(weights)) {
    cfg_ = ModelConfig::from_metadata(file_.metadata);
    bind_weights();
}

const float* Transformer::weight(const std::string& name, std::vector<size_t> shape) const {
    const Tensor<float>& t = file_.at(name);
    if (t.shape != shape) {
        Tensor<float> expected;
        expected.shape = shape;
        throw std::runtime_error("tensor " + name + " has shape " + t.shape_str() + ", expected " +
                                 expected.shape_str());
    }
    return t.data;
}

void Transformer::bind_weights() {
    const size_t V = cfg_.vocab_size, D = cfg_.dim, H = cfg_.hidden_dim;
    tok_embeddings_ = weight("tok_embeddings.weight", {V, D});
    final_norm_ = weight("norm.weight", {D});
    output_ = weight("output.weight", {V, D});
    layers_.clear();
    for (int l = 0; l < cfg_.n_layers; ++l) {
        const std::string p = "layers." + std::to_string(l) + ".";
        layers_.push_back(Layer{
            weight(p + "attention_norm.weight", {D}),
            weight(p + "attention.wq.weight", {D, D}),
            weight(p + "attention.wk.weight", {D, D}),
            weight(p + "attention.wv.weight", {D, D}),
            weight(p + "attention.wo.weight", {D, D}),
            weight(p + "ffn_norm.weight", {D}),
            weight(p + "feed_forward.w1.weight", {H, D}),
            weight(p + "feed_forward.w2.weight", {D, H}),
            weight(p + "feed_forward.w3.weight", {H, D}),
        });
    }
}

size_t Transformer::num_parameters() const {
    size_t n = 0;
    for (const auto& [name, t] : file_.tensors) n += t.numel();
    return n;
}

std::vector<float> Transformer::forward(const std::vector<int>& tokens, int start_pos, KVCache& cache,
                                        bool all_logits) const {
    const int T = static_cast<int>(tokens.size());
    const int D = cfg_.dim, H = cfg_.hidden_dim, V = cfg_.vocab_size;
    const int nh = cfg_.n_heads, hd = cfg_.head_dim();
    if (T == 0) throw std::invalid_argument("forward: empty token list");
    if (start_pos < 0 || start_pos + T > cache.capacity())
        throw std::out_of_range("forward: sequence exceeds KV cache capacity (" +
                                std::to_string(cache.capacity()) + ")");
    if (start_pos > cache.length())
        throw std::invalid_argument("forward: start_pos skips positions not present in the KV cache");

    std::vector<float> x(static_cast<size_t>(T) * D), xb(x.size()), q(x.size()), att(x.size()),
        tmp(x.size());
    std::vector<float> h1(static_cast<size_t>(T) * H), h3(h1.size());

    for (int t = 0; t < T; ++t) {
        const int tok = tokens[t];
        if (tok < 0 || tok >= V) throw std::out_of_range("forward: token id out of range");
        std::copy_n(tok_embeddings_ + static_cast<size_t>(tok) * D, D, x.data() + static_cast<size_t>(t) * D);
    }

    for (int l = 0; l < cfg_.n_layers; ++l) {
        const Layer& L = layers_[l];
        float* k_new = cache.k(l) + static_cast<size_t>(start_pos) * D;
        float* v_new = cache.v(l) + static_cast<size_t>(start_pos) * D;

        // --- attention block ---
        ops::rmsnorm(x.data(), L.attn_norm, xb.data(), T, D, cfg_.norm_eps);
        ops::linear(xb.data(), L.wq, q.data(), T, D, D);
        ops::linear(xb.data(), L.wk, k_new, T, D, D);  // K/V written straight into the cache
        ops::linear(xb.data(), L.wv, v_new, T, D, D);
        ops::rope_inplace(q.data(), T, nh, hd, start_pos, cfg_.rope_theta);
        ops::rope_inplace(k_new, T, nh, hd, start_pos, cfg_.rope_theta);
        ops::attention(q.data(), cache.k(l), cache.v(l), att.data(), T, start_pos, nh, hd);
        ops::linear(att.data(), L.wo, tmp.data(), T, D, D);
        ops::add_inplace(x.data(), tmp.data(), T * D);

        // --- SwiGLU feed-forward block ---
        ops::rmsnorm(x.data(), L.ffn_norm, xb.data(), T, D, cfg_.norm_eps);
        ops::linear(xb.data(), L.w1, h1.data(), T, D, H);
        ops::linear(xb.data(), L.w3, h3.data(), T, D, H);
        ops::silu_mul_inplace(h1.data(), h3.data(), T * H);
        ops::linear(h1.data(), L.w2, tmp.data(), T, H, D);
        ops::add_inplace(x.data(), tmp.data(), T * D);
    }
    cache.set_length(start_pos + T);

    const int rows = all_logits ? T : 1;
    const float* last = x.data() + static_cast<size_t>(T - rows) * D;
    ops::rmsnorm(last, final_norm_, xb.data(), rows, D, cfg_.norm_eps);
    std::vector<float> logits(static_cast<size_t>(rows) * V);
    ops::linear(xb.data(), output_, logits.data(), rows, D, V);
    return logits;
}
