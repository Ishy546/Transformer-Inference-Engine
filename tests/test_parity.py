"""End-to-end parity: the C++ engine must reproduce PyTorch logits and greedy generations."""
from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
import torch

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "tools"))
from export_model import export_model, load_checkpoint  # noqa: E402
from model import ModelConfig, Transformer  # noqa: E402

BINARY = Path(os.environ.get("TIE_BUILD_DIR", ROOT / "build")) / "run_model"
pytestmark = pytest.mark.skipif(not BINARY.exists(), reason=f"build the engine first ({BINARY} missing)")


@pytest.fixture(scope="module")
def tiny_model(tmp_path_factory):
    torch.manual_seed(0)
    cfg = ModelConfig(vocab_size=256, dim=64, n_layers=3, n_heads=4, hidden_dim=160, max_seq_len=96)
    model = Transformer(cfg).eval()
    with torch.no_grad():  # larger weights than the training init so logits are well separated
        for p in model.parameters():
            if p.dim() >= 2:
                p.normal_(0, 0.15)
    path = tmp_path_factory.mktemp("model") / "tiny.safetensors"
    export_model(model, path)
    return model, path


def run_logits(path: Path, tokens: list[int], vocab: int, tmp_path: Path, incremental: bool) -> np.ndarray:
    out = tmp_path / "logits.bin"
    cmd = [str(BINARY), str(path), "--tokens", ",".join(map(str, tokens)), "--logits-out", str(out)]
    if incremental:
        cmd.append("--incremental")
    subprocess.run(cmd, check=True, capture_output=True)
    return np.fromfile(out, dtype=np.float32).reshape(len(tokens), vocab)


@pytest.mark.parametrize("incremental", [False, True], ids=["prefill", "kv-cache-decode"])
@pytest.mark.parametrize("length", [1, 17, 96])
def test_logits_match_pytorch(tiny_model, tmp_path, incremental, length):
    model, path = tiny_model
    tokens = torch.randint(0, 256, (length,), generator=torch.Generator().manual_seed(length)).tolist()
    with torch.no_grad():
        expected = model(torch.tensor([tokens]))[0][0].numpy()
    got = run_logits(path, tokens, 256, tmp_path, incremental)
    np.testing.assert_allclose(got, expected, atol=2e-4, rtol=1e-4)


def test_greedy_generation_matches_pytorch(tiny_model):
    model, path = tiny_model
    prompt = list(b"To be, or not")
    expected = model.generate_greedy(prompt, 40)
    res = subprocess.run(
        [str(BINARY), str(path), "--tokens", ",".join(map(str, prompt)), "--steps", "40",
         "--temp", "0", "--print-ids"],
        check=True, capture_output=True, text=True,
    )
    got = [int(t) for t in res.stdout.strip().split(",")]
    assert got == expected


def test_kv_cache_and_recompute_generate_same_text(tiny_model):
    _, path = tiny_model
    common = [str(BINARY), str(path), "--prompt", "Hello", "--steps", "50", "--temp", "0.9",
              "--seed", "3", "--print-ids"]
    with_cache = subprocess.run(common, check=True, capture_output=True, text=True).stdout
    without = subprocess.run(common + ["--no-kv-cache"], check=True, capture_output=True, text=True).stdout
    assert with_cache == without


def test_engine_reports_errors(tmp_path):
    bad = tmp_path / "bad.safetensors"
    bad.write_bytes(b"\x00" * 4)
    res = subprocess.run([str(BINARY), str(bad)], capture_output=True, text=True)
    assert res.returncode != 0 and "error" in res.stderr


TRAINED = ROOT / "checkpoints" / "finetuned.pt"


@pytest.mark.skipif(not TRAINED.exists(), reason="no trained checkpoint (run scripts/run_pipeline.sh)")
def test_trained_checkpoint_parity(tmp_path):
    model = load_checkpoint(TRAINED).eval()
    path = tmp_path / "trained.safetensors"
    export_model(model, path)
    tokens = list(b"Alice was beginning to get very tired of sitting by her sister")
    with torch.no_grad():
        expected = model(torch.tensor([tokens]))[0][0].numpy()
    got = run_logits(path, tokens, 256, tmp_path, incremental=True)
    np.testing.assert_allclose(got, expected, atol=2e-4, rtol=1e-4)
