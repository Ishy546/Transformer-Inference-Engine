#include <cmath>

#include "ops_cuda.hpp"

namespace cuda_ops {
namespace {

constexpr int kBr = 64;  // query rows per block (one thread per query)
constexpr int kBc = 32;  // keys/values per shared-memory tile

// ---- attention ------------------------------------------------------------------------

template <int D>
__global__ void __launch_bounds__(kBr)
flash_attention_kernel(const float* __restrict__ Q, const float* __restrict__ K,
                       const float* __restrict__ V, float* __restrict__ O, int n_q, int kv_len,
                       int kv_stride, float scale, bool causal) {
    __shared__ float Ks[kBc][D];
    __shared__ float Vs[kBc][D];

    const int bh = blockIdx.y;
    const int row = blockIdx.x * kBr + threadIdx.x;
    const bool valid = row < n_q;
    const float* Qb = Q + static_cast<size_t>(bh) * n_q * D;
    const float* Kb = K + static_cast<size_t>(bh) * kv_stride * D;
    const float* Vb = V + static_cast<size_t>(bh) * kv_stride * D;
    const int q_offset = kv_len - n_q;  // absolute position of query 0 (causal alignment)
    const int q_pos = q_offset + row;

    float q[D], acc[D];
#pragma unroll
    for (int d = 0; d < D; ++d) {
        q[d] = valid ? Qb[static_cast<size_t>(row) * D + d] * scale : 0.0f;
        acc[d] = 0.0f;
    }
    float m = -INFINITY;  // running max of scores
    float l = 0.0f;       // running softmax denominator

    // Causal: no query in this block can see keys past the block's last query position.
    int kv_end = kv_len;
    if (causal) {
        const int last_row = min(n_q, static_cast<int>(blockIdx.x + 1) * kBr) - 1;
        kv_end = min(kv_len, q_offset + last_row + 1);
    }

    for (int kv0 = 0; kv0 < kv_end; kv0 += kBc) {
        // Cooperative load of one K/V tile into shared memory (all threads participate).
        for (int idx = threadIdx.x; idx < kBc * D; idx += kBr) {
            const int j = idx / D, d = idx % D, kj = kv0 + j;
            const bool in = kj < kv_len;
            Ks[j][d] = in ? Kb[static_cast<size_t>(kj) * D + d] : 0.0f;
            Vs[j][d] = in ? Vb[static_cast<size_t>(kj) * D + d] : 0.0f;
        }
        __syncthreads();

        if (valid) {
            int jmax = min(kBc, kv_len - kv0);
            if (causal) jmax = min(jmax, q_pos - kv0 + 1);
            if (jmax > 0) {
                float s[kBc];
                float tile_max = -INFINITY;
#pragma unroll
                for (int j = 0; j < kBc; ++j) {
                    float dot = 0.0f;
#pragma unroll
                    for (int d = 0; d < D; ++d) dot = fmaf(q[d], Ks[j][d], dot);
                    s[j] = j < jmax ? dot : -INFINITY;
                    tile_max = fmaxf(tile_max, s[j]);
                }
                // Online softmax: rescale previous accumulator to the new running max.
                const float m_new = fmaxf(m, tile_max);
                const float corr = __expf(m - m_new);  // 0 on the first tile (m = -inf)
                l *= corr;
#pragma unroll
                for (int d = 0; d < D; ++d) acc[d] *= corr;
#pragma unroll
                for (int j = 0; j < kBc; ++j) {
                    const float p = j < jmax ? __expf(s[j] - m_new) : 0.0f;
                    l += p;
#pragma unroll
                    for (int d = 0; d < D; ++d) acc[d] = fmaf(p, Vs[j][d], acc[d]);
                }
                m = m_new;
            }
        }
        __syncthreads();
    }

    if (valid) {
        const float inv = 1.0f / l;
        float* Ob = O + (static_cast<size_t>(bh) * n_q + row) * D;
#pragma unroll
        for (int d = 0; d < D; ++d) Ob[d] = acc[d] * inv;
    }
}

template <int D>
cudaError_t launch_flash(const float* q, const float* k, const float* v, float* o, int BH, int n_q,
                         int kv_len, int kv_stride, float scale, bool causal, cudaStream_t stream) {
    const dim3 grid((n_q + kBr - 1) / kBr, BH);
    flash_attention_kernel<D><<<grid, kBr, 0, stream>>>(q, k, v, o, n_q, kv_len, kv_stride, scale, causal);
    return cudaGetLastError();
}

// ---- RMSNorm --------------------------------------------------------------------------

__device__ __forceinline__ float warp_sum(float v) {
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) v += __shfl_xor_sync(0xffffffffu, v, off);
    return v;
}

__device__ float block_sum(float v) {
    __shared__ float partials[32];
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    v = warp_sum(v);
    if (lane == 0) partials[warp] = v;
    __syncthreads();
    const int n_warps = (blockDim.x + 31) >> 5;
    v = threadIdx.x < n_warps ? partials[threadIdx.x] : 0.0f;
    if (warp == 0) v = warp_sum(v);
    return v;  // valid in warp 0
}

__global__ void rmsnorm_kernel(const float* __restrict__ x, const float* __restrict__ w,
                               float* __restrict__ y, int dim, float eps) {
    const float* xr = x + static_cast<size_t>(blockIdx.x) * dim;
    float* yr = y + static_cast<size_t>(blockIdx.x) * dim;
    float ss = 0.0f;
    for (int i = threadIdx.x; i < dim; i += blockDim.x) ss = fmaf(xr[i], xr[i], ss);
    ss = block_sum(ss);
    __shared__ float inv;
    if (threadIdx.x == 0) inv = rsqrtf(ss / dim + eps);
    __syncthreads();
    for (int i = threadIdx.x; i < dim; i += blockDim.x) yr[i] = xr[i] * inv * w[i];
}

// ---- RoPE / SwiGLU / KV cache -----------------------------------------------------------

__global__ void rope_kernel(float* x, int n_heads, int head_dim, int start_pos, float theta) {
    const int t = blockIdx.x, h = blockIdx.y, i = threadIdx.x, half = head_dim / 2;
    if (i >= half) return;
    const float inv_freq = 1.0f / powf(theta, static_cast<float>(2 * i) / head_dim);
    const float angle = static_cast<float>(start_pos + t) * inv_freq;
    float s, c;
    sincosf(angle, &s, &c);
    float* xh = x + (static_cast<size_t>(t) * n_heads + h) * head_dim;
    const float x1 = xh[i], x2 = xh[i + half];
    xh[i] = x1 * c - x2 * s;
    xh[i + half] = x1 * s + x2 * c;
}

__global__ void silu_mul_kernel(float* gate, const float* up, long long n) {
    for (long long i = blockIdx.x * static_cast<long long>(blockDim.x) + threadIdx.x; i < n;
         i += static_cast<long long>(gridDim.x) * blockDim.x) {
        const float g = gate[i];
        gate[i] = g / (1.0f + __expf(-g)) * up[i];
    }
}

__global__ void kv_append_kernel(float* k_cache, float* v_cache, const float* k_new,
                                 const float* v_new, int T, int pos, int max_seq, int D, long long n) {
    for (long long i = blockIdx.x * static_cast<long long>(blockDim.x) + threadIdx.x; i < n;
         i += static_cast<long long>(gridDim.x) * blockDim.x) {
        const long long per_bh = static_cast<long long>(T) * D;
        const long long bh = i / per_bh, rem = i % per_bh;  // rem = t * D + d
        const long long dst = (bh * max_seq + pos) * D + rem;
        k_cache[dst] = k_new[i];
        v_cache[dst] = v_new[i];
    }
}

int grid_for(long long n, int block) {
    const long long blocks = (n + block - 1) / block;
    return static_cast<int>(blocks < 65535 ? (blocks > 0 ? blocks : 1) : 65535);
}

}  // namespace

cudaError_t flash_attention_forward(const float* q, const float* k, const float* v, float* o, int BH,
                                    int n_q, int kv_len, int kv_stride, int head_dim, float scale,
                                    bool causal, cudaStream_t stream) {
    if (BH <= 0 || n_q <= 0 || kv_len <= 0 || kv_stride < kv_len || BH > 65535) return cudaErrorInvalidValue;
    if (causal && n_q > kv_len) return cudaErrorInvalidValue;
    switch (head_dim) {
        case 32: return launch_flash<32>(q, k, v, o, BH, n_q, kv_len, kv_stride, scale, causal, stream);
        case 64: return launch_flash<64>(q, k, v, o, BH, n_q, kv_len, kv_stride, scale, causal, stream);
        case 128: return launch_flash<128>(q, k, v, o, BH, n_q, kv_len, kv_stride, scale, causal, stream);
        default: return cudaErrorInvalidValue;
    }
}

cudaError_t rmsnorm_forward(const float* x, const float* w, float* y, int rows, int dim, float eps,
                            cudaStream_t stream) {
    if (rows <= 0 || dim <= 0) return cudaErrorInvalidValue;
    rmsnorm_kernel<<<rows, 256, 0, stream>>>(x, w, y, dim, eps);
    return cudaGetLastError();
}

cudaError_t rope_forward(float* x, int T, int n_heads, int head_dim, int start_pos, float theta,
                         cudaStream_t stream) {
    if (T <= 0 || n_heads <= 0 || head_dim <= 0 || head_dim % 2 || head_dim > 2048 || n_heads > 65535)
        return cudaErrorInvalidValue;
    rope_kernel<<<dim3(T, n_heads), head_dim / 2, 0, stream>>>(x, n_heads, head_dim, start_pos, theta);
    return cudaGetLastError();
}

cudaError_t silu_mul_forward(float* gate, const float* up, long long n, cudaStream_t stream) {
    if (n <= 0) return cudaSuccess;
    silu_mul_kernel<<<grid_for(n, 256), 256, 0, stream>>>(gate, up, n);
    return cudaGetLastError();
}

cudaError_t kv_cache_append(float* k_cache, float* v_cache, const float* k_new, const float* v_new,
                            int BH, int T, int pos, int max_seq, int head_dim, cudaStream_t stream) {
    if (BH <= 0 || T <= 0 || pos < 0 || pos + T > max_seq) return cudaErrorInvalidValue;
    const long long n = static_cast<long long>(BH) * T * head_dim;
    kv_append_kernel<<<grid_for(n, 256), 256, 0, stream>>>(k_cache, v_cache, k_new, v_new, T, pos,
                                                            max_seq, head_dim, n);
    return cudaGetLastError();
}

}  // namespace cuda_ops
