#include "ops.hpp"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <vector>

namespace ops {

static inline float dot(const float* a, const float* b, int n) {
    float s = 0.0f;
#pragma omp simd reduction(+ : s)
    for (int i = 0; i < n; ++i) s += a[i] * b[i];
    return s;
}

void linear(const float* x, const float* W, float* y, int M, int K, int N) {
    const long work = static_cast<long>(M) * N * K;
#pragma omp parallel for collapse(2) schedule(static) if (work > 65536)
    for (int m = 0; m < M; ++m) {
        for (int n = 0; n < N; ++n) {
            y[static_cast<size_t>(m) * N + n] =
                dot(x + static_cast<size_t>(m) * K, W + static_cast<size_t>(n) * K, K);
        }
    }
}

void rmsnorm(const float* x, const float* w, float* y, int M, int D, float eps) {
    for (int m = 0; m < M; ++m) {
        const float* xr = x + static_cast<size_t>(m) * D;
        float* yr = y + static_cast<size_t>(m) * D;
        const float ms = dot(xr, xr, D) / static_cast<float>(D);
        const float inv = 1.0f / std::sqrt(ms + eps);
        for (int i = 0; i < D; ++i) yr[i] = xr[i] * inv * w[i];
    }
}

void softmax_inplace(float* x, int n) {
    const float mx = *std::max_element(x, x + n);
    float sum = 0.0f;
    for (int i = 0; i < n; ++i) {
        x[i] = std::exp(x[i] - mx);
        sum += x[i];
    }
    const float inv = 1.0f / sum;
    for (int i = 0; i < n; ++i) x[i] *= inv;
}

void rope_inplace(float* x, int T, int n_heads, int head_dim, int start_pos, float theta) {
    const int half = head_dim / 2;
    const int D = n_heads * head_dim;
    for (int t = 0; t < T; ++t) {
        const float pos = static_cast<float>(start_pos + t);
        for (int i = 0; i < half; ++i) {
            // Matches PyTorch: inv_freq = 1 / theta^(2i/d), angle = pos * inv_freq (float32)
            const float inv_freq = 1.0f / std::pow(theta, static_cast<float>(2 * i) / head_dim);
            const float angle = pos * inv_freq;
            const float c = std::cos(angle), s = std::sin(angle);
            for (int h = 0; h < n_heads; ++h) {
                float* xh = x + static_cast<size_t>(t) * D + h * head_dim;
                const float x1 = xh[i], x2 = xh[i + half];
                xh[i] = x1 * c - x2 * s;
                xh[i + half] = x1 * s + x2 * c;
            }
        }
    }
}

void silu_mul_inplace(float* gate, const float* up, int n) {
    for (int i = 0; i < n; ++i) {
        const float g = gate[i];
        gate[i] = g / (1.0f + std::exp(-g)) * up[i];
    }
}

void add_inplace(float* out, const float* x, int n) {
    for (int i = 0; i < n; ++i) out[i] += x[i];
}

void attention(const float* q, const float* k_cache, const float* v_cache, float* out, int T,
               int start_pos, int n_heads, int head_dim) {
    const int D = n_heads * head_dim;
    const float scale = 1.0f / std::sqrt(static_cast<float>(head_dim));
#pragma omp parallel if (static_cast<long>(T) * n_heads * (start_pos + T) * head_dim > 65536)
    {
        std::vector<float> scores(static_cast<size_t>(start_pos + T));
#pragma omp for collapse(2) schedule(static)
        for (int t = 0; t < T; ++t) {
            for (int h = 0; h < n_heads; ++h) {
                const int pos = start_pos + t;  // causal: attend to keys 0..pos
                const float* qh = q + static_cast<size_t>(t) * D + h * head_dim;
                for (int j = 0; j <= pos; ++j)
                    scores[j] = dot(qh, k_cache + static_cast<size_t>(j) * D + h * head_dim, head_dim) * scale;
                softmax_inplace(scores.data(), pos + 1);

                float* oh = out + static_cast<size_t>(t) * D + h * head_dim;
                std::fill(oh, oh + head_dim, 0.0f);
                for (int j = 0; j <= pos; ++j) {
                    const float p = scores[j];
                    const float* vh = v_cache + static_cast<size_t>(j) * D + h * head_dim;
#pragma omp simd
                    for (int d = 0; d < head_dim; ++d) oh[d] += p * vh[d];
                }
            }
        }
    }
}

}  // namespace ops
