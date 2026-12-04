"""Export a training checkpoint (.pt) to the engine's safetensors format.

usage: python tools/export_model.py checkpoints/finetuned.pt checkpoints/model.safetensors
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import torch
from safetensors.torch import save_file

sys.path.insert(0, str(Path(__file__).resolve().parent))
from model import ModelConfig, Transformer  # noqa: E402


def export_model(model: Transformer, path: str | Path) -> None:
    tensors = {k: v.detach().float().contiguous().cpu() for k, v in model.state_dict().items()}
    metadata = {k: str(v) for k, v in model.cfg.to_dict().items()}
    save_file(tensors, str(path), metadata=metadata)


def load_checkpoint(path: str | Path) -> Transformer:
    ckpt = torch.load(path, map_location="cpu", weights_only=False)
    model = Transformer(ModelConfig(**ckpt["config"]))
    model.load_state_dict(ckpt["model"])
    return model


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("checkpoint")
    ap.add_argument("output")
    args = ap.parse_args()
    model = load_checkpoint(args.checkpoint)
    export_model(model, args.output)
    print(f"exported {model.num_parameters():,} parameters -> {args.output}")


if __name__ == "__main__":
    main()
