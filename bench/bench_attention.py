"""Benchmark the CUDA flash-attention kernel against PyTorch (requires a CUDA GPU).

Compares, at each sequence length:
  - tie_flash   : this repo's tiled online-softmax kernel (kernels/ops.cu)
  - torch_naive : eager PyTorch  softmax(QK^T / sqrt(d) + mask) @ V   (materializes N x N)
  - torch_sdpa  : F.scaled_dot_product_attention (PyTorch's fused kernels)
reporting latency, peak extra GPU memory, and throughput.

usage: python bench/bench_attention.py [--lengths 512 1024 2048] [--batch 4] [--heads 8] [--head-dim 64]
"""
from __future__ import annotations

import argparse
import json
import re
import statistics
import sys
from pathlib import Path

import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "kernels"))


def torch_naive(q, k, v, causal: bool):
    n = q.shape[-2]
    s = (q @ k.transpose(-1, -2)) / q.shape[-1] ** 0.5
    if causal:
        mask = torch.ones(n, n, device=q.device, dtype=torch.bool).triu(1)
        s = s.masked_fill(mask, float("-inf"))
    return s.softmax(-1) @ v


def time_ms(fn, warmup: int, iters: int) -> float:
    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()
    times = []
    for _ in range(iters):
        start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        start.record()
        fn()
        end.record()
        torch.cuda.synchronize()
        times.append(start.elapsed_time(end))
    return statistics.median(times)


def peak_extra_mb(fn) -> float:
    """Peak memory allocated during fn() beyond what was already live (output + workspace)."""
    torch.cuda.synchronize()
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    base = torch.cuda.memory_allocated()
    out = fn()
    torch.cuda.synchronize()
    peak = torch.cuda.max_memory_allocated() - base
    del out
    return peak / 2**20


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--lengths", type=int, nargs="+", default=[512, 1024, 2048])
    ap.add_argument("--batch", type=int, default=4)
    ap.add_argument("--heads", type=int, default=8)
    ap.add_argument("--head-dim", type=int, default=64)
    ap.add_argument("--no-causal", action="store_true")
    ap.add_argument("--warmup", type=int, default=10)
    ap.add_argument("--iters", type=int, default=50)
    args = ap.parse_args()
    if not torch.cuda.is_available():
        sys.exit("CUDA GPU required (try Google Colab: Runtime -> Change runtime type -> GPU)")

    from build_ext import load_ext

    ext = load_ext()
    causal = not args.no_causal
    gpu = torch.cuda.get_device_name()
    torch.backends.cuda.matmul.allow_tf32 = False  # keep the fp32 comparison apples-to-apples
    print(f"GPU: {gpu} | torch {torch.__version__} | B={args.batch} H={args.heads} "
          f"D={args.head_dim} causal={causal} fp32\n")

    impls = {
        "tie_flash": lambda q, k, v: ext.flash_attention(q, k, v, causal),
        "torch_naive": lambda q, k, v: torch_naive(q, k, v, causal),
        "torch_sdpa": lambda q, k, v: F.scaled_dot_product_attention(q, k, v, is_causal=causal),
    }
    rows = []
    header = f"| {'impl':<12} | {'seq_len':>7} | {'latency ms':>10} | {'peak extra MB':>13} | {'tokens/s':>12} | {'TFLOP/s':>7} | {'max err':>8} |"
    print(header)
    print("|" + "|".join("-" * (len(c)) for c in header.split("|")[1:-1]) + "|")
    for n in args.lengths:
        torch.manual_seed(0)
        q, k, v = (torch.randn(args.batch, args.heads, n, args.head_dim, device="cuda") for _ in range(3))
        reference = F.scaled_dot_product_attention(q, k, v, is_causal=causal)
        flops = 4 * args.batch * args.heads * n * n * args.head_dim * (0.5 if causal else 1.0)
        for name, fn in impls.items():
            try:
                err = (fn(q, k, v) - reference).abs().max().item()
                ms = time_ms(lambda: fn(q, k, v), args.warmup, args.iters)
                mem = peak_extra_mb(lambda: fn(q, k, v))
            except torch.cuda.OutOfMemoryError:
                print(f"| {name:<12} | {n:>7} | {'OOM':>10} | {'-':>13} | {'-':>12} | {'-':>7} | {'-':>8} |")
                torch.cuda.empty_cache()
                continue
            row = {"impl": name, "seq_len": n, "latency_ms": ms, "peak_extra_mb": mem,
                   "tokens_per_s": args.batch * n / (ms / 1e3), "tflops": flops / (ms / 1e3) / 1e12,
                   "max_abs_err_vs_sdpa": err}
            rows.append(row)
            print(f"| {name:<12} | {n:>7} | {ms:>10.3f} | {mem:>13.1f} | {row['tokens_per_s']:>12,.0f} | "
                  f"{row['tflops']:>7.2f} | {err:>8.1e} |")

    out_dir = ROOT / "bench" / "results"
    out_dir.mkdir(exist_ok=True)
    out = out_dir / f"attention_{re.sub(r'[^A-Za-z0-9]+', '_', gpu).strip('_')}.json"
    out.write_text(json.dumps({"gpu": gpu, "torch": torch.__version__, "config": vars(args), "results": rows},
                              indent=2))
    print(f"\nsaved {out}")


if __name__ == "__main__":
    main()
