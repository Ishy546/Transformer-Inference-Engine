"""Benchmark autoregressive decoding in the C++ engine with vs. without the KV cache (CPU).

usage: python bench/bench_decode.py [--model checkpoints/model.safetensors] [--steps 64 128 240]
"""
from __future__ import annotations

import argparse
import json
import re
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def run(binary: Path, model: Path, steps: int, cache: bool, prompt: str) -> dict:
    cmd = [str(binary), str(model), "--prompt", prompt, "--steps", str(steps), "--temp", "0", "--quiet"]
    if not cache:
        cmd.append("--no-kv-cache")
    res = subprocess.run(cmd, check=True, capture_output=True, text=True)
    stats = dict(re.findall(r"(\w+)=([\w.]+)", res.stderr.split("[stats]")[-1]))
    return {k: (v if k == "kv_cache" else float(v)) for k, v in stats.items()}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default=str(ROOT / "checkpoints" / "model.safetensors"))
    ap.add_argument("--binary", default=str(ROOT / "build" / "run_model"))
    ap.add_argument("--steps", type=int, nargs="+", default=[64, 128, 240])
    ap.add_argument("--repeats", type=int, default=3)
    ap.add_argument("--prompt", default="Alice was")
    args = ap.parse_args()

    rows = []
    print(f"| {'new tokens':>10} | {'KV cache':>8} | {'decode ms':>10} | {'tokens/s':>9} | {'speedup':>7} |")
    print(f"|{'-' * 12}|{'-' * 10}|{'-' * 12}|{'-' * 11}|{'-' * 9}|")
    for steps in args.steps:
        results = {}
        for cache in (False, True):
            runs = [run(Path(args.binary), Path(args.model), steps, cache, args.prompt) for _ in range(args.repeats)]
            best = min(runs, key=lambda r: r["decode_ms"])
            results[cache] = best
        for cache in (False, True):
            r = results[cache]
            speedup = results[False]["decode_ms"] / r["decode_ms"]
            rows.append({"new_tokens": steps, "kv_cache": cache, "decode_ms": r["decode_ms"],
                         "tokens_per_s": r["decode_tok_per_s"], "speedup": speedup})
            print(f"| {steps:>10} | {'on' if cache else 'off':>8} | {r['decode_ms']:>10.1f} | "
                  f"{r['decode_tok_per_s']:>9.1f} | {speedup:>6.1f}x |")

    out = ROOT / "bench" / "results" / "decode_cpu.json"
    out.parent.mkdir(exist_ok=True)
    out.write_text(json.dumps(rows, indent=2))
    print(f"\nsaved {out}")


if __name__ == "__main__":
    main()
