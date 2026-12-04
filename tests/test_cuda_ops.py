"""CUDA kernel correctness vs PyTorch. Skipped automatically on machines without a GPU."""
from __future__ import annotations

import sys
from pathlib import Path

import pytest
import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "kernels"))
sys.path.insert(0, str(ROOT / "tools"))

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA not available")
ATOL = RTOL = 2e-4


@pytest.fixture(scope="module")
def ext():
    from build_ext import load_ext

    return load_ext()


def ref_attention(q, k, v, causal, kv_len=None):
    """float64 reference; causal mask aligned to the end of the keys (like the KV-cache case)."""
    kv_len = kv_len or k.shape[2]
    q64, k64, v64 = q.double(), k[:, :, :kv_len].double(), v[:, :, :kv_len].double()
    s = q64 @ k64.transpose(-1, -2) / q.shape[-1] ** 0.5
    if causal:
        n_q = q.shape[2]
        i = torch.arange(n_q, device=q.device)[:, None] + (kv_len - n_q)
        j = torch.arange(kv_len, device=q.device)[None, :]
        s = s.masked_fill(j > i, float("-inf"))
    return (s.softmax(-1) @ v64).float()


@pytest.mark.parametrize("causal", [True, False])
@pytest.mark.parametrize("head_dim", [32, 64, 128])
@pytest.mark.parametrize("seq_len", [1, 5, 64, 100, 257])
def test_flash_attention_matches_reference(ext, seq_len, head_dim, causal):
    torch.manual_seed(seq_len * head_dim)
    q, k, v = (torch.randn(2, 3, seq_len, head_dim, device="cuda") for _ in range(3))
    out = ext.flash_attention(q, k, v, causal)
    torch.testing.assert_close(out, ref_attention(q, k, v, causal), atol=ATOL, rtol=RTOL)


@pytest.mark.parametrize("seq_len", [128, 1000])
def test_flash_attention_matches_sdpa(ext, seq_len):
    torch.manual_seed(0)
    q, k, v = (torch.randn(1, 8, seq_len, 64, device="cuda") for _ in range(3))
    expected = F.scaled_dot_product_attention(q, k, v, is_causal=True)
    torch.testing.assert_close(ext.flash_attention(q, k, v, True), expected, atol=ATOL, rtol=RTOL)


def test_cross_attention_shapes(ext):
    q = torch.randn(1, 2, 10, 64, device="cuda")
    k, v = torch.randn(1, 2, 70, 64, device="cuda"), torch.randn(1, 2, 70, 64, device="cuda")
    torch.testing.assert_close(ext.flash_attention(q, k, v, False), ref_attention(q, k, v, False),
                               atol=ATOL, rtol=RTOL)


def test_kv_cache_decode_matches_full_attention(ext):
    """Prefill into a preallocated cache, then decode token-by-token; must equal full causal attention."""
    torch.manual_seed(1)
    B, H, D, S, prefill, total = 2, 4, 64, 128, 40, 50
    q, k, v = (torch.randn(B, H, total, D, device="cuda") for _ in range(3))
    expected = ref_attention(q, k, v, causal=True)

    k_cache = torch.zeros(B, H, S, D, device="cuda")
    v_cache = torch.zeros_like(k_cache)
    ext.kv_cache_append_(k_cache, v_cache, k[:, :, :prefill].contiguous(), v[:, :, :prefill].contiguous(), 0)
    out = ext.flash_attention(q[:, :, :prefill].contiguous(), k_cache, v_cache, True, prefill)
    torch.testing.assert_close(out, expected[:, :, :prefill], atol=ATOL, rtol=RTOL)

    for pos in range(prefill, total):
        ext.kv_cache_append_(k_cache, v_cache, k[:, :, pos : pos + 1].contiguous(),
                             v[:, :, pos : pos + 1].contiguous(), pos)
        step = ext.flash_attention(q[:, :, pos : pos + 1].contiguous(), k_cache, v_cache, True, pos + 1)
        torch.testing.assert_close(step, expected[:, :, pos : pos + 1], atol=ATOL, rtol=RTOL)
    torch.testing.assert_close(k_cache[:, :, :total], k)
    assert k_cache[:, :, total:].abs().sum() == 0


@pytest.mark.parametrize("dim", [64, 384, 1000, 4096])
def test_rmsnorm(ext, dim):
    from model import RMSNorm

    x = torch.randn(7, dim, device="cuda")
    norm = RMSNorm(dim, 1e-5).cuda()
    with torch.no_grad():
        norm.weight.normal_()
        expected = norm(x)
    torch.testing.assert_close(ext.rmsnorm(x, norm.weight.detach().contiguous(), 1e-5), expected,
                               atol=ATOL, rtol=RTOL)


@pytest.mark.parametrize("start_pos", [0, 37])
def test_rope_matches_pytorch_model(ext, start_pos):
    from model import apply_rope

    x = torch.randn(20, 4, 64, device="cuda")
    expected = apply_rope(x[None], start_pos, 10000.0)[0]
    ext.rope_(x, start_pos, 10000.0)
    torch.testing.assert_close(x, expected, atol=ATOL, rtol=RTOL)


def test_silu_mul(ext):
    g, u = torch.randn(3, 1001, device="cuda"), torch.randn(3, 1001, device="cuda")
    expected = F.silu(g) * u
    ext.silu_mul_(g, u)
    torch.testing.assert_close(g, expected, atol=ATOL, rtol=RTOL)


def test_rejects_bad_inputs(ext):
    q = torch.randn(1, 1, 8, 48, device="cuda")  # unsupported head_dim
    with pytest.raises(RuntimeError):
        ext.flash_attention(q, q, q, True)
    with pytest.raises(RuntimeError):
        ext.flash_attention(torch.randn(1, 1, 8, 64), torch.randn(1, 1, 8, 64), torch.randn(1, 1, 8, 64), True)
    cache = torch.zeros(1, 1, 4, 64, device="cuda")
    with pytest.raises(RuntimeError):
        ext.kv_cache_append_(cache, cache.clone(), torch.zeros(1, 1, 2, 64, device="cuda"),
                             torch.zeros(1, 1, 2, 64, device="cuda"), 3)
