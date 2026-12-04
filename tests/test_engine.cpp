// Self-contained unit tests for the CPU engine (no external framework).
#include <cmath>
#include <cstdio>
#include <functional>
#include <iostream>
#include <random>
#include <set>
#include <string>
#include <tuple>
#include <vector>

#include "generate.hpp"
#include "model.hpp"
#include "ops.hpp"
#include "safetensors.hpp"
#include "tensor.hpp"

// ---- tiny test harness --------------------------------------------------------------

struct TestFailure : std::runtime_error {
    using std::runtime_error::runtime_error;
};
struct TestCase {
    const char* name;
    std::function<void()> fn;
};
static std::vector<TestCase>& registry() {
    static std::vector<TestCase> r;
    return r;
}
struct Registrar {
    Registrar(const char* n, std::function<void()> f) { registry().push_back({n, std::move(f)}); }
};
#define TEST(name)                                     \
    static void name();                                \
    static Registrar registrar_##name(#name, name);    \
    static void name()
#define CHECK(cond)                                                                              \
    do {                                                                                         \
        if (!(cond))                                                                             \
            throw TestFailure(std::string(__FILE__) + ":" + std::to_string(__LINE__) + ": " #cond); \
    } while (0)
#define CHECK_NEAR(a, b, tol)                                                                  \
    do {                                                                                       \
        const double va_ = (a), vb_ = (b);                                                     \
        if (!(std::fabs(va_ - vb_) <= (tol)))                                                  \
            throw TestFailure(std::string(__FILE__) + ":" + std::to_string(__LINE__) + ": " +  \
                              #a " = " + std::to_string(va_) + " vs " #b " = " + std::to_string(vb_)); \
    } while (0)
#define CHECK_THROWS(expr)                     \
    do {                                       \
        bool threw_ = false;                   \
        try { expr; } catch (...) { threw_ = true; } \
        CHECK(threw_ && "expected exception: " #expr); \
    } while (0)

// ---- helpers ------------------------------------------------------------------------

static std::vector<float> randn(size_t n, std::mt19937& rng, float stddev = 1.0f) {
    std::normal_distribution<float> d(0.0f, stddev);
    std::vector<float> v(n);
    for (float& x : v) x = d(rng);
    return v;
}

static double max_abs_diff(const std::vector<float>& a, const std::vector<float>& b) {
    CHECK(a.size() == b.size());
    double m = 0;
    for (size_t i = 0; i < a.size(); ++i) m = std::max(m, std::fabs(double(a[i]) - b[i]));
    return m;
}

static SafeTensorsFile random_model_weights(const ModelConfig& cfg, unsigned seed) {
    std::mt19937 rng(seed);
    SafeTensorsFile f;
    f.metadata = cfg.to_metadata();
    auto add = [&](const std::string& name, std::vector<size_t> shape, float stddev, bool ones = false) {
        Tensor<float> t(shape);
        auto vals = randn(t.numel(), rng, stddev);
        for (size_t i = 0; i < t.numel(); ++i) t.data[i] = ones ? 1.0f + 0.1f * vals[i] : vals[i];
        f.tensors.emplace(name, std::move(t));
    };
    const size_t V = cfg.vocab_size, D = cfg.dim, H = cfg.hidden_dim;
    const float s = 0.2f;
    add("tok_embeddings.weight", {V, D}, 1.0f);
    add("norm.weight", {D}, 1.0f, true);
    add("output.weight", {V, D}, s);
    for (int l = 0; l < cfg.n_layers; ++l) {
        const std::string p = "layers." + std::to_string(l) + ".";
        add(p + "attention_norm.weight", {D}, 1.0f, true);
        add(p + "ffn_norm.weight", {D}, 1.0f, true);
        for (const char* w : {"wq", "wk", "wv", "wo"}) add(p + "attention." + w + ".weight", {D, D}, s);
        add(p + "feed_forward.w1.weight", {H, D}, s);
        add(p + "feed_forward.w2.weight", {D, H}, s);
        add(p + "feed_forward.w3.weight", {H, D}, s);
    }
    return f;
}

static ModelConfig tiny_config() {
    ModelConfig c;
    c.vocab_size = 64;
    c.dim = 32;
    c.n_layers = 2;
    c.n_heads = 4;
    c.hidden_dim = 80;
    c.max_seq_len = 48;
    return c;
}

// Naive reference: full [T_total x T_total] causal attention, no cache tricks.
static std::vector<float> naive_attention(const std::vector<float>& q, const std::vector<float>& k,
                                          const std::vector<float>& v, int T, int start_pos, int nh, int hd) {
    const int D = nh * hd;
    std::vector<float> out(static_cast<size_t>(T) * D, 0.0f);
    for (int t = 0; t < T; ++t)
        for (int h = 0; h < nh; ++h) {
            const int pos = start_pos + t;
            std::vector<double> s(pos + 1);
            double mx = -1e300;
            for (int j = 0; j <= pos; ++j) {
                double d = 0;
                for (int e = 0; e < hd; ++e) d += double(q[t * D + h * hd + e]) * k[j * D + h * hd + e];
                s[j] = d / std::sqrt(double(hd));
                mx = std::max(mx, s[j]);
            }
            double sum = 0;
            for (double& x : s) sum += (x = std::exp(x - mx));
            for (int e = 0; e < hd; ++e) {
                double acc = 0;
                for (int j = 0; j <= pos; ++j) acc += s[j] / sum * v[j * D + h * hd + e];
                out[t * D + h * hd + e] = static_cast<float>(acc);
            }
        }
    return out;
}

// ---- Tensor -------------------------------------------------------------------------

TEST(tensor_strides_and_indexing) {
    Tensor<double> t({2, 3, 4});
    CHECK(t.strides == (std::vector<size_t>{12, 4, 1}));
    CHECK(t.numel() == 24);
    t(1, 2, 3) = 3.14;
    CHECK(t.data[23] == 3.14);
    CHECK(t.is_contiguous());
}

TEST(tensor_bounds_and_rank_checks) {
    Tensor<float> t({2, 3});
    CHECK_THROWS(t(2, 0));
    CHECK_THROWS(t(0, 3));
    CHECK_THROWS(t(0));
}

TEST(tensor_view_shares_memory) {
    Tensor<float> t({2, 6});
    Tensor<float> v = t.view({3, 4});
    CHECK(!v.owns_data);
    v(2, 3) = 7.0f;
    CHECK(t(1, 5) == 7.0f);
    CHECK_THROWS(t.view({5, 5}));
    // Transposed (non-contiguous) view via custom strides
    Tensor<float> tt(t.data, {6, 2}, {1, 6});
    CHECK(!tt.is_contiguous());
    CHECK(tt(5, 1) == 7.0f);
}

TEST(tensor_copy_is_deep_and_move_keeps_data) {
    Tensor<float> a({4});
    a(0) = 1.0f;
    Tensor<float> b = a;  // copy must get its own buffer, not alias a's
    b(0) = 2.0f;
    CHECK(a(0) == 1.0f);
    CHECK(b.data == b.storage.data());
    Tensor<float> c = std::move(b);
    CHECK(c(0) == 2.0f);
    CHECK(c.data == c.storage.data());
    std::vector<Tensor<float>> many;
    for (int i = 0; i < 50; ++i) { many.emplace_back(std::vector<size_t>{3}); many.back()(0) = float(i); }
    for (int i = 0; i < 50; ++i) CHECK(many[i](0) == float(i));  // survives vector reallocation
}

// ---- safetensors --------------------------------------------------------------------

TEST(safetensors_roundtrip) {
    SafeTensorsFile f;
    f.metadata["dim"] = "8";
    f.metadata["note"] = "quote\" and \\ backslash";
    Tensor<float> a({2, 3});
    for (size_t i = 0; i < a.numel(); ++i) a.data[i] = float(i) * 0.5f;
    f.tensors.emplace("a", a);
    f.tensors.emplace("b.weight", Tensor<float>({5}));
    const std::string path = "test_roundtrip.safetensors";
    save_safetensors(path, f);
    SafeTensorsFile g = load_safetensors(path);
    std::remove(path.c_str());
    CHECK(g.metadata == f.metadata);
    CHECK(g.at("a").shape == (std::vector<size_t>{2, 3}));
    CHECK(g.at("a")(1, 2) == 2.5f);
    CHECK(g.at("b.weight").numel() == 5);
    CHECK_THROWS(g.at("missing"));
}

TEST(safetensors_rejects_corrupt_files) {
    CHECK_THROWS(load_safetensors("does_not_exist.safetensors"));
    const std::string path = "test_corrupt.safetensors";
    {
        std::FILE* fp = std::fopen(path.c_str(), "wb");
        const unsigned char len[8] = {200, 0, 0, 0, 0, 0, 0, 0};  // header longer than file
        std::fwrite(len, 1, 8, fp);
        std::fputs("{}", fp);
        std::fclose(fp);
    }
    CHECK_THROWS(load_safetensors(path));
    std::remove(path.c_str());
}

// ---- ops ----------------------------------------------------------------------------

TEST(linear_matches_naive) {
    std::mt19937 rng(1);
    for (auto [M, K, N] : std::vector<std::tuple<int, int, int>>{{1, 7, 5}, {3, 33, 17}, {16, 64, 96}}) {
        auto x = randn(size_t(M) * K, rng), W = randn(size_t(N) * K, rng);
        std::vector<float> y(size_t(M) * N);
        ops::linear(x.data(), W.data(), y.data(), M, K, N);
        for (int m = 0; m < M; ++m)
            for (int n = 0; n < N; ++n) {
                double r = 0;
                for (int k = 0; k < K; ++k) r += double(x[m * K + k]) * W[n * K + k];
                CHECK_NEAR(y[m * N + n], r, 1e-4);
            }
    }
}

TEST(rmsnorm_matches_reference) {
    std::mt19937 rng(2);
    const int M = 3, D = 10;
    auto x = randn(M * D, rng), w = randn(D, rng);
    std::vector<float> y(M * D);
    ops::rmsnorm(x.data(), w.data(), y.data(), M, D, 1e-5f);
    for (int m = 0; m < M; ++m) {
        double ms = 0;
        for (int i = 0; i < D; ++i) ms += double(x[m * D + i]) * x[m * D + i];
        const double inv = 1.0 / std::sqrt(ms / D + 1e-5);
        for (int i = 0; i < D; ++i) CHECK_NEAR(y[m * D + i], x[m * D + i] * inv * w[i], 1e-5);
    }
}

TEST(softmax_is_normalized_and_stable) {
    std::vector<float> x = {1000.0f, 1001.0f, 999.0f, -1e30f};
    ops::softmax_inplace(x.data(), 4);
    double sum = 0;
    for (float p : x) { CHECK(std::isfinite(p)); sum += p; }
    CHECK_NEAR(sum, 1.0, 1e-6);
    CHECK(x[1] > x[0] && x[0] > x[2]);
    CHECK_NEAR(x[3], 0.0, 1e-12);
}

TEST(rope_identity_at_zero_and_norm_preserving) {
    std::mt19937 rng(3);
    const int nh = 2, hd = 8, D = nh * hd;
    auto x = randn(D, rng);
    auto y = x;
    ops::rope_inplace(y.data(), 1, nh, hd, 0, 10000.0f);
    CHECK(max_abs_diff(x, y) < 1e-7);
    ops::rope_inplace(y.data(), 1, nh, hd, 37, 10000.0f);
    for (int h = 0; h < nh; ++h) {
        double n1 = 0, n2 = 0;
        for (int e = 0; e < hd; ++e) { n1 += x[h * hd + e] * x[h * hd + e]; n2 += y[h * hd + e] * y[h * hd + e]; }
        CHECK_NEAR(n1, n2, 1e-4);
    }
}

TEST(rope_scores_depend_only_on_relative_position) {
    std::mt19937 rng(4);
    const int hd = 16;
    auto q = randn(hd, rng), k = randn(hd, rng);
    auto score = [&](int m, int n) {
        auto qq = q, kk = k;
        ops::rope_inplace(qq.data(), 1, 1, hd, m, 10000.0f);
        ops::rope_inplace(kk.data(), 1, 1, hd, n, 10000.0f);
        double s = 0;
        for (int e = 0; e < hd; ++e) s += qq[e] * kk[e];
        return s;
    };
    CHECK_NEAR(score(5, 2), score(13, 10), 1e-4);
    CHECK_NEAR(score(20, 20), score(0, 0), 1e-4);
}

TEST(attention_matches_naive_reference) {
    std::mt19937 rng(5);
    const int nh = 3, hd = 8, D = nh * hd;
    for (auto [T, start] : std::vector<std::pair<int, int>>{{1, 0}, {7, 0}, {4, 9}, {1, 20}}) {
        const int total = start + T;
        auto q = randn(size_t(T) * D, rng), k = randn(size_t(total) * D, rng), v = randn(size_t(total) * D, rng);
        std::vector<float> out(size_t(T) * D);
        ops::attention(q.data(), k.data(), v.data(), out.data(), T, start, nh, hd);
        CHECK(max_abs_diff(out, naive_attention(q, k, v, T, start, nh, hd)) < 1e-5);
    }
}

TEST(attention_is_causal) {
    // Position 0 can only see itself, so its output must equal v[0] exactly.
    std::mt19937 rng(6);
    const int nh = 2, hd = 4, D = nh * hd, T = 5;
    auto q = randn(T * D, rng), k = randn(T * D, rng), v = randn(T * D, rng);
    std::vector<float> out(T * D);
    ops::attention(q.data(), k.data(), v.data(), out.data(), T, 0, nh, hd);
    for (int e = 0; e < D; ++e) CHECK_NEAR(out[e], v[e], 1e-6);
    // Changing a future key/value must not change earlier outputs.
    auto k2 = k, v2 = v;
    for (int e = 0; e < D; ++e) { k2[4 * D + e] += 5.0f; v2[4 * D + e] -= 3.0f; }
    std::vector<float> out2(T * D);
    ops::attention(q.data(), k2.data(), v2.data(), out2.data(), T, 0, nh, hd);
    for (int i = 0; i < 4 * D; ++i) CHECK(out[i] == out2[i]);
}

// ---- model + KV cache ---------------------------------------------------------------

TEST(model_rejects_bad_weights_and_inputs) {
    ModelConfig cfg = tiny_config();
    auto w = random_model_weights(cfg, 7);
    auto bad = w;
    bad.tensors.erase("layers.1.feed_forward.w2.weight");
    CHECK_THROWS(Transformer{bad});
    auto bad_shape = w;
    bad_shape.tensors["norm.weight"] = Tensor<float>({size_t(cfg.dim) + 1});
    CHECK_THROWS(Transformer{bad_shape});

    Transformer model(w);
    KVCache cache(cfg);
    CHECK_THROWS(model.forward({}, 0, cache));
    CHECK_THROWS(model.forward({cfg.vocab_size}, 0, cache));
    CHECK_THROWS(model.forward(std::vector<int>(cfg.max_seq_len + 1, 1), 0, cache));
    CHECK_THROWS(model.forward({1}, 5, cache));  // skips uncached positions
}

TEST(kv_cache_incremental_matches_full_forward) {
    ModelConfig cfg = tiny_config();
    Transformer model(random_model_weights(cfg, 8));
    std::mt19937 rng(9);
    std::vector<int> toks(30);
    for (int& t : toks) t = int(rng() % cfg.vocab_size);
    const int V = cfg.vocab_size;

    KVCache full_cache(cfg);
    auto full = model.forward(toks, 0, full_cache, true);  // [T, V]

    // One token at a time through the KV cache.
    KVCache inc_cache(cfg);
    std::vector<float> inc;
    for (size_t t = 0; t < toks.size(); ++t) {
        auto step = model.forward({toks[t]}, int(t), inc_cache);
        inc.insert(inc.end(), step.begin(), step.end());
    }
    CHECK(max_abs_diff(full, inc) < 1e-4);

    // Uneven chunks (prefill + chunked continuation).
    KVCache chunk_cache(cfg);
    std::vector<float> chunked;
    size_t pos = 0;
    for (size_t len : {7, 1, 5, 2, 15}) {
        std::vector<int> chunk(toks.begin() + pos, toks.begin() + pos + len);
        auto out = model.forward(chunk, int(pos), chunk_cache, true);
        chunked.insert(chunked.end(), out.begin(), out.end());
        pos += len;
    }
    CHECK(chunked.size() == size_t(30 * V));
    CHECK(max_abs_diff(full, chunked) < 1e-4);
    CHECK(chunk_cache.length() == 30);
}

TEST(model_loads_from_disk) {
    ModelConfig cfg = tiny_config();
    auto w = random_model_weights(cfg, 10);
    const std::string path = "test_model.safetensors";
    save_safetensors(path, w);
    Transformer from_disk(path);
    std::remove(path.c_str());
    Transformer in_mem(w);
    KVCache c1(cfg), c2(cfg);
    CHECK(from_disk.config().hidden_dim == cfg.hidden_dim);
    CHECK(max_abs_diff(from_disk.forward({1, 2, 3}, 0, c1), in_mem.forward({1, 2, 3}, 0, c2)) == 0.0);
}

// ---- sampling + generation ----------------------------------------------------------

TEST(sampler_greedy_and_topk) {
    std::vector<float> logits = {0.1f, 2.0f, -1.0f, 1.9f, 0.5f};
    Sampler greedy({0.0f, 40, 1.0f, 1});
    CHECK(greedy.sample(logits.data(), 5) == 1);
    Sampler top1({1.0f, 1, 1.0f, 1});
    CHECK(top1.sample(logits.data(), 5) == 1);

    Sampler top2({1.0f, 2, 1.0f, 123});
    std::set<int> seen;
    for (int i = 0; i < 2000; ++i) seen.insert(top2.sample(logits.data(), 5));
    CHECK(seen == (std::set<int>{1, 3}));

    Sampler nucleus({1.0f, 0, 0.01f, 5});  // tiny top_p -> only the best token
    for (int i = 0; i < 100; ++i) CHECK(nucleus.sample(logits.data(), 5) == 1);
}

TEST(sampler_is_reproducible_and_matches_distribution) {
    std::vector<float> logits = {std::log(0.5f), std::log(0.3f), std::log(0.2f)};
    Sampler a({1.0f, 0, 1.0f, 99}), b({1.0f, 0, 1.0f, 99});
    int counts[3] = {0, 0, 0};
    for (int i = 0; i < 20000; ++i) {
        const int x = a.sample(logits.data(), 3);
        CHECK(x == b.sample(logits.data(), 3));
        counts[x]++;
    }
    CHECK_NEAR(counts[0] / 20000.0, 0.5, 0.02);
    CHECK_NEAR(counts[1] / 20000.0, 0.3, 0.02);
    CHECK_NEAR(counts[2] / 20000.0, 0.2, 0.02);
}

TEST(generation_with_and_without_kv_cache_is_identical) {
    ModelConfig cfg = tiny_config();
    Transformer model(random_model_weights(cfg, 11));
    KVCache cache(cfg);
    for (float temp : {0.0f, 0.9f}) {
        Sampler s1({temp, 10, 1.0f, 7}), s2({temp, 10, 1.0f, 7});
        GenerationStats st;
        int streamed = 0;
        auto with = generate(model, cache, {1, 2, 3, 4}, 25, s1, true, &st, [&](int) { ++streamed; });
        auto without = generate(model, cache, {1, 2, 3, 4}, 25, s2, false);
        CHECK(with == without);
        CHECK(with.size() == 25 && streamed == 25);
        CHECK(st.prompt_tokens == 4 && st.generated_tokens == 25 && st.decode_steps == 24);
    }
}

TEST(generation_stops_at_context_limit) {
    ModelConfig cfg = tiny_config();
    Transformer model(random_model_weights(cfg, 12));
    KVCache cache(cfg);
    Sampler s({0.0f, 0, 1.0f, 1});
    auto out = generate(model, cache, {1, 2, 3}, 1000, s);
    CHECK(int(out.size()) == cfg.max_seq_len - 3);
    CHECK_THROWS(generate(model, cache, {}, 5, s));
}

TEST(byte_tokenizer_roundtrip) {
    const std::string text = "Hello, wörld! ✓\n";
    auto ids = ByteTokenizer::encode(text);
    CHECK(ids.size() == text.size());
    for (int id : ids) CHECK(id >= 0 && id < 256);
    CHECK(ByteTokenizer::decode(ids) == text);
}

// ---- runner -------------------------------------------------------------------------

int main() {
    int failed = 0;
    for (const auto& t : registry()) {
        try {
            t.fn();
            std::cout << "[PASS] " << t.name << "\n";
        } catch (const std::exception& e) {
            ++failed;
            std::cout << "[FAIL] " << t.name << ": " << e.what() << "\n";
        }
    }
    std::cout << (registry().size() - failed) << "/" << registry().size() << " tests passed\n";
    return failed ? 1 : 0;
}
