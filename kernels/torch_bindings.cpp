// PyTorch bindings for the CUDA kernels, so they can be tested and benchmarked against PyTorch.
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAStream.h>
#include <torch/extension.h>

#include <cmath>

#include "ops_cuda.hpp"

#define CHECK_INPUT(x)                                                       \
    TORCH_CHECK((x).is_cuda(), #x " must be a CUDA tensor");                 \
    TORCH_CHECK((x).is_contiguous(), #x " must be contiguous");              \
    TORCH_CHECK((x).scalar_type() == torch::kFloat32, #x " must be float32")

static void check_cuda(cudaError_t e) {
    TORCH_CHECK(e == cudaSuccess, "CUDA kernel error: ", cudaGetErrorString(e));
}

// q: [B, H, n_q, D]; k, v: [B, H, S, D]. Uses the first kv_len rows of k/v (-1 = all S).
torch::Tensor flash_attention(torch::Tensor q, torch::Tensor k, torch::Tensor v, bool causal,
                              int64_t kv_len) {
    CHECK_INPUT(q);
    CHECK_INPUT(k);
    CHECK_INPUT(v);
    TORCH_CHECK(q.dim() == 4 && k.dim() == 4, "expected [B, H, N, D] tensors");
    TORCH_CHECK(k.sizes() == v.sizes(), "k and v must have the same shape");
    TORCH_CHECK(k.size(0) == q.size(0) && k.size(1) == q.size(1) && k.size(3) == q.size(3),
                "q and k/v batch, heads, and head_dim must match");
    const int64_t D = q.size(3), n_q = q.size(2), S = k.size(2);
    if (kv_len < 0) kv_len = S;
    TORCH_CHECK(kv_len >= 1 && kv_len <= S, "kv_len out of range");
    TORCH_CHECK(D == 32 || D == 64 || D == 128, "head_dim must be 32, 64, or 128");
    TORCH_CHECK(!causal || n_q <= kv_len, "causal attention needs n_q <= kv_len");

    const c10::cuda::CUDAGuard guard(q.device());
    auto o = torch::empty_like(q);
    check_cuda(cuda_ops::flash_attention_forward(
        q.data_ptr<float>(), k.data_ptr<float>(), v.data_ptr<float>(), o.data_ptr<float>(),
        static_cast<int>(q.size(0) * q.size(1)), static_cast<int>(n_q), static_cast<int>(kv_len),
        static_cast<int>(S), static_cast<int>(D), 1.0f / std::sqrt(static_cast<float>(D)), causal,
        c10::cuda::getCurrentCUDAStream()));
    return o;
}

torch::Tensor rmsnorm(torch::Tensor x, torch::Tensor w, double eps) {
    CHECK_INPUT(x);
    CHECK_INPUT(w);
    const int64_t D = x.size(-1);
    TORCH_CHECK(w.numel() == D, "weight size must match last dim");
    const c10::cuda::CUDAGuard guard(x.device());
    auto y = torch::empty_like(x);
    check_cuda(cuda_ops::rmsnorm_forward(x.data_ptr<float>(), w.data_ptr<float>(), y.data_ptr<float>(),
                                         static_cast<int>(x.numel() / D), static_cast<int>(D),
                                         static_cast<float>(eps), c10::cuda::getCurrentCUDAStream()));
    return y;
}

// x: [T, H, head_dim], modified in place.
void rope_(torch::Tensor x, int64_t start_pos, double theta) {
    CHECK_INPUT(x);
    TORCH_CHECK(x.dim() == 3, "expected [T, H, head_dim]");
    const c10::cuda::CUDAGuard guard(x.device());
    check_cuda(cuda_ops::rope_forward(x.data_ptr<float>(), static_cast<int>(x.size(0)),
                                      static_cast<int>(x.size(1)), static_cast<int>(x.size(2)),
                                      static_cast<int>(start_pos), static_cast<float>(theta),
                                      c10::cuda::getCurrentCUDAStream()));
}

void silu_mul_(torch::Tensor gate, torch::Tensor up) {
    CHECK_INPUT(gate);
    CHECK_INPUT(up);
    TORCH_CHECK(gate.sizes() == up.sizes(), "gate and up must match");
    const c10::cuda::CUDAGuard guard(gate.device());
    check_cuda(cuda_ops::silu_mul_forward(gate.data_ptr<float>(), up.data_ptr<float>(), gate.numel(),
                                          c10::cuda::getCurrentCUDAStream()));
}

// caches: [B, H, S, D]; new: [B, H, T, D] -> caches[:, :, pos:pos+T]
void kv_cache_append_(torch::Tensor k_cache, torch::Tensor v_cache, torch::Tensor k_new,
                      torch::Tensor v_new, int64_t pos) {
    CHECK_INPUT(k_cache);
    CHECK_INPUT(v_cache);
    CHECK_INPUT(k_new);
    CHECK_INPUT(v_new);
    TORCH_CHECK(k_cache.dim() == 4 && k_new.dim() == 4, "expected [B, H, N, D] tensors");
    TORCH_CHECK(k_cache.sizes() == v_cache.sizes() && k_new.sizes() == v_new.sizes(), "shape mismatch");
    TORCH_CHECK(k_new.size(0) == k_cache.size(0) && k_new.size(1) == k_cache.size(1) &&
                    k_new.size(3) == k_cache.size(3), "cache/new shape mismatch");
    TORCH_CHECK(pos >= 0 && pos + k_new.size(2) <= k_cache.size(2), "KV cache overflow");
    const c10::cuda::CUDAGuard guard(k_cache.device());
    check_cuda(cuda_ops::kv_cache_append(
        k_cache.data_ptr<float>(), v_cache.data_ptr<float>(), k_new.data_ptr<float>(),
        v_new.data_ptr<float>(), static_cast<int>(k_new.size(0) * k_new.size(1)),
        static_cast<int>(k_new.size(2)), static_cast<int>(pos), static_cast<int>(k_cache.size(2)),
        static_cast<int>(k_cache.size(3)), c10::cuda::getCurrentCUDAStream()));
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("flash_attention", &flash_attention, "Tiled flash attention forward", py::arg("q"),
          py::arg("k"), py::arg("v"), py::arg("causal") = true, py::arg("kv_len") = -1);
    m.def("rmsnorm", &rmsnorm, "RMSNorm", py::arg("x"), py::arg("w"), py::arg("eps") = 1e-5);
    m.def("rope_", &rope_, "In-place RoPE", py::arg("x"), py::arg("start_pos"), py::arg("theta") = 10000.0);
    m.def("silu_mul_", &silu_mul_, "gate = silu(gate) * up");
    m.def("kv_cache_append_", &kv_cache_append_, "Append K/V to cache");
}
