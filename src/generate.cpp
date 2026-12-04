#include "generate.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <numeric>
#include <stdexcept>

int Sampler::argmax(const float* logits, int n) {
    return static_cast<int>(std::max_element(logits, logits + n) - logits);
}

int Sampler::sample(const float* logits, int n) {
    if (cfg_.temperature <= 0.0f || cfg_.top_k == 1) return argmax(logits, n);

    std::vector<int> idx(n);
    std::iota(idx.begin(), idx.end(), 0);
    const int k = (cfg_.top_k > 0 && cfg_.top_k < n) ? cfg_.top_k : n;
    std::partial_sort(idx.begin(), idx.begin() + k, idx.end(),
                      [&](int a, int b) { return logits[a] > logits[b]; });

    std::vector<float> probs(k);
    const float mx = logits[idx[0]];
    float sum = 0.0f;
    for (int i = 0; i < k; ++i) {
        probs[i] = std::exp((logits[idx[i]] - mx) / cfg_.temperature);
        sum += probs[i];
    }
    for (float& p : probs) p /= sum;

    int keep = k;
    if (cfg_.top_p < 1.0f) {  // nucleus: smallest prefix whose mass >= top_p
        float cum = 0.0f;
        for (int i = 0; i < k; ++i) {
            cum += probs[i];
            if (cum >= cfg_.top_p) { keep = i + 1; break; }
        }
    }
    const float mass = std::accumulate(probs.begin(), probs.begin() + keep, 0.0f);
    std::uniform_real_distribution<float> dist(0.0f, mass);
    const float r = dist(rng_);
    float cum = 0.0f;
    for (int i = 0; i < keep; ++i) {
        cum += probs[i];
        if (r < cum) return idx[i];
    }
    return idx[keep - 1];
}

std::vector<int> generate(const Transformer& model, KVCache& cache, const std::vector<int>& prompt,
                          int max_new_tokens, Sampler& sampler, bool use_kv_cache,
                          GenerationStats* stats, const std::function<void(int)>& on_token) {
    using clock = std::chrono::steady_clock;
    auto ms_since = [](clock::time_point t0) {
        return std::chrono::duration<double, std::milli>(clock::now() - t0).count();
    };
    if (prompt.empty()) throw std::invalid_argument("generate: prompt must contain at least one token");
    if (static_cast<int>(prompt.size()) >= cache.capacity())
        throw std::invalid_argument("generate: prompt does not fit in the context window");

    const int vocab = model.config().vocab_size;
    max_new_tokens = std::min(max_new_tokens, cache.capacity() - static_cast<int>(prompt.size()));

    GenerationStats st;
    st.prompt_tokens = static_cast<int>(prompt.size());
    cache.clear();

    auto t0 = clock::now();
    std::vector<float> logits = model.forward(prompt, 0, cache);
    st.prefill_ms = ms_since(t0);

    std::vector<int> seq = prompt, out;
    t0 = clock::now();
    for (int i = 0; i < max_new_tokens; ++i) {
        const int next = sampler.sample(logits.data(), vocab);
        out.push_back(next);
        seq.push_back(next);
        if (on_token) on_token(next);
        if (i + 1 == max_new_tokens) break;

        if (use_kv_cache) {
            logits = model.forward({next}, static_cast<int>(seq.size()) - 1, cache);
        } else {
            cache.clear();  // baseline: recompute every position from scratch
            logits = model.forward(seq, 0, cache);
        }
        ++st.decode_steps;
    }
    st.decode_ms = ms_since(t0);
    st.generated_tokens = static_cast<int>(out.size());
    if (stats) *stats = st;
    return out;
}
