# Evidence: 11th Gen Intel(R) Core(TM) i7-1185G7 @ 3.00GHz

```
date:        2026-12-08 01:22:58 UTC
git commit:  134c7eb53d6986383300e1c56146e6f0b78aae37 (uncommitted changes)
os:          Linux 5.15.167.4-microsoft-standard-WSL2 x86_64
cpu:         11th Gen Intel(R) Core(TM) i7-1185G7 @ 3.00GHz (8 threads)
compiler:    c++ (Ubuntu 13.3.0-6ubuntu2~24.04.1) 13.3.0
python:      Python 3.12.3
torch:       2.15.0+cpu cuda None
gpu:         none (CUDA tests and attention benchmark skipped)
```

| Step | Result | Log |
|---|---|---|
| Build (CMake) | pass | `build.log` |
| C++ unit tests | pass | `cpp_tests.log` |
| Python tests (parity + CUDA) | pass | `pytest.log` |
| Text generation (C++ engine) | pass | `samples.log` |
| KV-cache decode benchmark (CPU) | pass | `decode_bench.log` |
| CUDA attention benchmark | skipped (no GPU) | |

**C++ tests:** 21/21 tests passed  
**Python tests:**  10 passed, 42 skipped in 3.41s 

## KV cache vs full recompute (C++ engine, CPU)

| new tokens | KV cache |  decode ms |  tokens/s | speedup |
|------------|----------|------------|-----------|---------|
|         64 |      off |      175.6 |     358.8 |    1.0x |
|         64 |       on |       12.0 |    5250.3 |   14.6x |
|        128 |      off |      676.0 |     187.9 |    1.0x |
|        128 |       on |       30.5 |    4162.9 |   22.2x |
|        240 |      off |     2907.9 |      82.2 |    1.0x |
|        240 |       on |       48.3 |    4950.8 |   60.2x |

## Generation samples

```
---- prompt: "Alice was" (temp 0.8, top-k 40, seed 1) ----
Alice was going out of the court.

“Ah, there—” Begun, to the Mock Turtle.”

“You can’t attended it,” said the Gryphon like to see in
     _Come in a soldiers, and read of the name of its head
in[stats] params=918656 prompt_tokens=9 generated=200 prefill_ms=30.45 decode_ms=53.78 decode_tok_per_s=3700.5 kv_cache=on kv_cache_mb=1.00


---- prompt: "The Queen said" (temp 0.8, top-k 40, seed 1) ----
The Queen said to have been winter was the hedgehog one for; except
the engrosly this. Alice really were felt over looking to see what
the stame as she bit sure as well be a care or the foot of the
house. She could[stats] params=918656 prompt_tokens=14 generated=200 prefill_ms=2.52 decode_ms=97.20 decode_tok_per_s=2047.3 kv_cache=on kv_cache_mb=1.00


---- prompt: "ROMEO:" (temp 0.8, top-k 40, seed 1) ----
ROMEO:

Alite done that it think of few and the rooLizers, “and they
afree,” added at once she heard an large off with the confused hear its
mouth.

“You mean you would pence,” said the King, “it [stats] params=918656 prompt_tokens=6 generated=200 prefill_ms=82.12 decode_ms=47.78 decode_tok_per_s=4164.9 kv_cache=on kv_cache_mb=1.00


```
