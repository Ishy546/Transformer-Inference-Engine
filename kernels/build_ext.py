"""JIT-compile the CUDA kernels as a PyTorch extension (needs nvcc + ninja)."""
from __future__ import annotations

from pathlib import Path

HERE = Path(__file__).resolve().parent


def load_ext(verbose: bool = False):
    from torch.utils.cpp_extension import load

    return load(
        name="tie_cuda_ops",
        sources=[str(HERE / "torch_bindings.cpp"), str(HERE / "ops.cu")],
        extra_include_paths=[str(HERE)],
        extra_cflags=["-O3"],
        extra_cuda_cflags=["-O3", "-lineinfo"],
        verbose=verbose,
    )
