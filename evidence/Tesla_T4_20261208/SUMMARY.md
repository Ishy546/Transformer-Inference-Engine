# Evidence: Tesla T4

```
date:        2026-12-08 01:27:29 UTC
git commit:  1b53e828c945543a9bc69ba53737eaefd388503a
os:          Linux 6.6.159+ x86_64
cpu:         Intel(R) Xeon(R) CPU @ 2.00GHz (2 threads)
compiler:    c++ (Ubuntu 13.3.0-6ubuntu2~24.04.1) 13.3.0
python:      Python 3.13.16
torch:       2.14.1+cu130 cuda 13.0
gpu:         Tesla T4, 15360 MiB, 580.82.07
nvcc:        Build cuda_13.0.r13.0/compiler.36424714_0
```

| Step | Result | Log |
|---|---|---|
| Download data | pass | `data.log` |
| Pretrain (Shakespeare) | **FAIL (exit 1)** | `pretrain.log` |
| Fine-tune (Alice) | **FAIL (exit 1)** | `finetune.log` |
| Export to safetensors | **FAIL (exit 1)** | `export.log` |
| Build (CMake) | pass | `build.log` |
| C++ unit tests | pass | `cpp_tests.log` |
| Python tests (parity + CUDA) | pass | `pytest.log` |
| Text generation / decode benchmark | skipped (no checkpoints/model.safetensors; rerun with --train) | |
| CUDA attention benchmark vs PyTorch | pass | `attention_bench.log` |

**C++ tests:** 21/21 tests passed  
**Python tests:**  51 passed, 1 skipped in 116.14s (0:01:56) 

## CUDA attention vs PyTorch

GPU: Tesla T4 | torch 2.14.1+cu130 | B=4 H=8 D=64 causal=True fp32

| impl         | seq_len | latency ms | peak extra MB |     tokens/s | TFLOP/s |  max err |
|--------------|---------|------------|---------------|--------------|---------|----------|
| tie_flash    |     512 |      1.508 |           4.0 |    1,358,076 |    0.71 |  4.8e-07 |
| torch_naive  |     512 |      2.047 |          68.2 |    1,000,485 |    0.52 |  7.2e-07 |
| torch_sdpa   |     512 |      0.824 |           4.0 |    2,486,789 |    1.30 |  0.0e+00 |
| tie_flash    |    1024 |      2.226 |           8.0 |    1,840,310 |    1.93 |  4.2e-07 |
| torch_naive  |    1024 |      7.080 |         265.0 |      578,525 |    0.61 |  9.5e-07 |
| torch_sdpa   |    1024 |      1.579 |           8.0 |    2,593,692 |    2.72 |  0.0e+00 |
| tie_flash    |    2048 |      7.794 |          16.0 |    1,051,056 |    2.20 |  4.8e-07 |
| torch_naive  |    2048 |     27.681 |        1044.0 |      295,938 |    0.62 |  8.6e-07 |
| torch_sdpa   |    2048 |      5.906 |          16.0 |    1,387,064 |    2.91 |  0.0e+00 |

## Training

```
```
