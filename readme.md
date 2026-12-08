# Transformer Inference Engine

A from-scratch C++/CUDA inference engine for Llama-style decoder transformers, plus a PyTorch
training/fine-tuning pipeline that exports weights the engine runs end to end.

- **C++ engine (CPU)**: strided `Tensor`, safetensors loader, RMSNorm, RoPE, causal multi-head
  attention, SwiGLU MLP, **KV cache**, and **autoregressive decoding** with greedy / temperature /
  top-k / top-p sampling. Multi-threaded with OpenMP.
- **CUDA kernels**: tiled **FlashAttention-style** attention (online softmax, O(N) memory; also used
  for KV-cache decode), RMSNorm (warp-shuffle reduction), RoPE, SwiGLU, KV-cache append.
  Exposed to PyTorch via a JIT extension for testing and benchmarking.
- **Training**: byte-level Llama-style model (0.92M params), pretrained on Tiny Shakespeare and
  fine-tuned on *Alice in Wonderland*, exported to safetensors and generated with the C++ engine.

```
include/         tensor.hpp, safetensors.hpp, ops.hpp, model.hpp, generate.hpp
src/             CPU implementation + run_model CLI
kernels/         ops.cu (CUDA kernels), torch_bindings.cpp, build_ext.py
tools/           model.py (PyTorch reference), train.py, export_model.py, prepare_data.py
tests/           test_engine.cpp (C++ unit), test_parity.py (C++ vs PyTorch), test_cuda_ops.py (GPU)
bench/           bench_attention.py (CUDA vs PyTorch), bench_decode.py (KV cache on/off)
scripts/         run_pipeline.sh (data -> pretrain -> fine-tune -> export -> build -> generate)
```

## Quick start (Linux / WSL)

```bash
python3 -m venv .venv && . .venv/bin/activate
pip install torch --index-url https://download.pytorch.org/whl/cpu
pip install numpy safetensors pytest cmake

./build.sh                      # configure, build, run C++ unit tests
pytest tests/                   # parity tests (CUDA tests auto-skip without a GPU)
scripts/run_pipeline.sh         # download data, train, fine-tune, export, generate
./build/run_model checkpoints/model.safetensors --prompt "Alice was" --steps 300 --temp 0.8
```

`run_model` options: `--temp`, `--top-k`, `--top-p`, `--seed`, `--steps`, `--no-kv-cache`
(recompute baseline), `--print-ids`, and `--tokens/--logits-out/--incremental` for testing.

## Reproducing the results (evidence)

`scripts/collect_evidence.sh [--train]` builds the engine, runs every test and benchmark the
machine supports, and writes logs plus a `SUMMARY.md` to `evidence/<device>_<date>/`
(environment and git commit, test logs, JUnit XML, benchmark JSON, generation samples).

GPU run (free T4): [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Ishy546/Transformer-Inference-Engine/blob/main/notebooks/colab_gpu_benchmark.ipynb)
runs the same script with CUDA tests and the attention benchmark enabled, then downloads
`evidence.zip`.

## CUDA kernels on a GPU (manual)

```bash
git clone https://github.com/Ishy546/Transformer-Inference-Engine.git && cd Transformer-Inference-Engine
pip install ninja safetensors pytest
pytest tests/test_cuda_ops.py -v           # kernel correctness vs PyTorch
python bench/bench_attention.py            # seq lengths 512 / 1024 / 2048
./build.sh                                 # also builds engine_cuda when nvcc is present
```

The benchmark compares the kernel with eager PyTorch attention (`softmax(QK^T)V`, which
materializes the N x N matrix) and `F.scaled_dot_product_attention`, reporting median latency
(CUDA events), peak extra GPU memory, tokens/s, and TFLOP/s.

## Results

Raw logs for every number below are in [`evidence/`](evidence/).

### CUDA attention vs. PyTorch (Tesla T4, fp32, causal, B=4 H=8 D=64)

From [`evidence/Tesla_T4_20261208`](evidence/Tesla_T4_20261208/SUMMARY.md):

| Seq len | This kernel | Eager PyTorch | PyTorch SDPA | Peak memory (kernel / eager) |
|---|---|---|---|---|
| 512 | 1.51 ms | 2.05 ms | 0.82 ms | 4 MB / 68 MB |
| 1024 | 2.23 ms | 7.08 ms | 1.58 ms | 8 MB / 265 MB |
| 2048 | 7.79 ms | 27.68 ms | 5.91 ms | 16 MB / 1,044 MB |

At 2048 tokens the kernel is **3.6x faster than eager attention with 65x less peak memory**
(it allocates only the output; eager attention materializes the N x N score matrix), and
reaches ~76% of the speed of PyTorch's fused SDPA. Max error vs. SDPA is 5e-7. All 51 GPU and
parity tests pass on the T4.

### Training (dim 128, 4 layers, 4 heads, 0.92M params, byte-level vocab 256) (dim 128, 4 layers, 4 heads, 0.92M params, byte-level vocab 256):

| Stage | Data | Steps | Val loss |
|---|---|---|---|
| Pretrain | Tiny Shakespeare (1.0 MB) | 2000 @ 128 ctx | 5.54 → 1.52 |
| Fine-tune | Alice in Wonderland (145 KB) | 350 of 400 @ 256 ctx (best checkpoint) | 3.33 → 1.31 |

Sample from the C++ engine (`--prompt "Alice was" --temp 0.8 --top-k 40 --seed 1`):

```
Alice was going out of the court.

"Ah, there—" Begun, to the Mock Turtle."

"You can't attended it," said the Gryphon like to see in
```

### KV cache vs. full recompute (C++ engine, i7-1185G7, 8 threads)

From [`evidence/11th_Gen_Intel_R_Core_TM_i7_1185G7_3_00GHz_20261207`](evidence/11th_Gen_Intel_R_Core_TM_i7_1185G7_3_00GHz_20261207/SUMMARY.md)
(greedy decode, best of 3):

| New tokens | No cache (tok/s) | KV cache (tok/s) | Speedup |
|---|---|---|---|
| 64 | 359 | 5,250 | 14.6x |
| 128 | 188 | 4,163 | 22.2x |
| 240 | 82 | 4,951 | 60.2x |

Without the cache each step re-runs the whole sequence (O(n²) total work); with it each step is a
single-token forward pass, so throughput stays flat as the sequence grows.

## How correctness is tested

| Test | What it checks |
|---|---|
| `tests/test_engine.cpp` | Tensor strides/views/copy semantics, safetensors round-trip and corrupt-file rejection, every op against naive references, RoPE relative-position property, causal masking, **KV-cache incremental/chunked decode == full forward**, sampler distributions, generation with vs. without cache |
| `tests/test_parity.py` | C++ logits == PyTorch logits (atol 2e-4) for prefill and token-by-token KV-cache decode; greedy generation token-for-token identical; trained checkpoint parity |
| `tests/test_cuda_ops.py` | Flash attention vs. float64 reference and SDPA (head dims 32/64/128, odd lengths, causal/non-causal, cross-attention), KV-cache prefill + decode, RMSNorm, RoPE, SwiGLU, input validation |

## Design notes

- **Layout** matches PyTorch `nn.Linear` (`[out, in]`), so exported weights load with no transposes.
  Parameter names mirror `tools/model.py`; the config travels in the safetensors `__metadata__`.
- **KV cache**: K/V projections are written directly into a preallocated `[layers, max_seq, dim]`
  cache. A forward call processes any chunk `[start_pos, start_pos+T)`, so prefill, chunked
  prefill, and single-token decode share one code path.
- **Flash attention kernel**: one thread per query row (64 per block), K/V tiles of 32 rows staged
  in shared memory, running max/denominator rescaling so the score matrix is never stored. Causal
  blocks skip tiles entirely past their last query. Queries align to the end of the keys, so
  the same kernel serves prefill and cached decode (`kv_stride` lets K/V be a padded cache).
- **Limitations**: fp32 only; at head_dim 128 the kernel spills registers (head_dim 32/64 do not);
  no tensor cores; the end-to-end engine runs on CPU (the CUDA kernels are standalone ops).
