#pragma once

// CPU reference kernels. All buffers are contiguous row-major float32.
namespace ops {

// y[M,N] = x[M,K] @ W[N,K]^T   (W uses the PyTorch nn.Linear [out, in] layout)
void linear(const float* x, const float* W, float* y, int M, int K, int N);

// y[m,:] = x[m,:] / sqrt(mean(x[m,:]^2) + eps) * w
void rmsnorm(const float* x, const float* w, float* y, int M, int D, float eps);

void softmax_inplace(float* x, int n);

// Rotary embeddings ("rotate_half" convention) applied in place to x[T, n_heads*head_dim];
// row t is at absolute position start_pos + t.
void rope_inplace(float* x, int T, int n_heads, int head_dim, int start_pos, float theta);

// gate = silu(gate) * up
void silu_mul_inplace(float* gate, const float* up, int n);

// out += x
void add_inplace(float* out, const float* x, int n);

// Causal multi-head attention over a KV cache.
//   q:       [T, n_heads*head_dim]       queries at positions start_pos .. start_pos+T-1
//   k_cache: [>= start_pos+T, n_heads*head_dim]
//   v_cache: same as k_cache
//   out:     [T, n_heads*head_dim]
void attention(const float* q, const float* k_cache, const float* v_cache, float* out, int T,
               int start_pos, int n_heads, int head_dim);

}  // namespace ops
