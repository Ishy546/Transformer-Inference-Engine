#pragma once

#include <cuda_runtime.h>

// CUDA kernels for the inference engine. All tensors are contiguous float32 in device memory.
namespace cuda_ops {

// Tiled FlashAttention-style forward pass with online softmax: never materializes the
// [n_q x kv_len] score matrix, so extra memory is O(1) per query instead of O(N^2).
//   q: [BH, n_q, D]   k, v: [BH, kv_stride, D] (first kv_len rows valid)   o: [BH, n_q, D]
// kv_stride > kv_len lets k/v be a preallocated KV cache. With causal=true, queries are
// aligned to the end of the keys: query i sits at position (kv_len - n_q + i), which covers
// both prefill (n_q == kv_len) and cached decode (n_q == 1). head_dim must be 32, 64 or 128.
cudaError_t flash_attention_forward(const float* q, const float* k, const float* v, float* o, int BH,
                                    int n_q, int kv_len, int kv_stride, int head_dim, float scale,
                                    bool causal, cudaStream_t stream);

// y[r, :] = x[r, :] * rsqrt(mean(x[r, :]^2) + eps) * w
cudaError_t rmsnorm_forward(const float* x, const float* w, float* y, int rows, int dim, float eps,
                            cudaStream_t stream);

// In-place rotary embedding ("rotate_half") on x: [T, n_heads, head_dim]; row t is at start_pos + t.
cudaError_t rope_forward(float* x, int T, int n_heads, int head_dim, int start_pos, float theta,
                         cudaStream_t stream);

// gate = silu(gate) * up
cudaError_t silu_mul_forward(float* gate, const float* up, long long n, cudaStream_t stream);

// Copy new keys/values [BH, T, D] into caches [BH, max_seq, D] at positions [pos, pos + T).
cudaError_t kv_cache_append(float* k_cache, float* v_cache, const float* k_new, const float* v_new,
                            int BH, int T, int pos, int max_seq, int head_dim, cudaStream_t stream);

}  // namespace cuda_ops
