"""Train (or fine-tune, with --init-from) the byte-level Llama-style model.

pretrain:  python tools/train.py --data data/shakespeare.txt --out checkpoints/pretrained.pt
finetune:  python tools/train.py --data data/alice.txt --init-from checkpoints/pretrained.pt \
               --out checkpoints/finetuned.pt --steps 600 --lr 3e-4
"""
from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from model import ModelConfig, Transformer  # noqa: E402


def get_batch(data: np.ndarray, batch_size: int, seq_len: int, gen: torch.Generator):
    ix = torch.randint(len(data) - seq_len - 1, (batch_size,), generator=gen)
    x = torch.stack([torch.from_numpy(data[i : i + seq_len].astype(np.int64)) for i in ix.tolist()])
    y = torch.stack([torch.from_numpy(data[i + 1 : i + 1 + seq_len].astype(np.int64)) for i in ix.tolist()])
    return x, y


@torch.no_grad()
def estimate_loss(model, data, batch_size, seq_len, iters=20) -> float:
    model.eval()
    device = next(model.parameters()).device
    gen = torch.Generator().manual_seed(1234)  # fixed batches -> comparable numbers
    losses = []
    for _ in range(iters):
        x, y = get_batch(data, batch_size, seq_len, gen)
        losses.append(model(x.to(device), y.to(device))[1].item())
    model.train()
    return float(np.mean(losses))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--init-from", help="checkpoint to fine-tune from")
    ap.add_argument("--steps", type=int, default=2000)
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument("--seq-len", type=int, default=128)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--warmup", type=int, default=100)
    ap.add_argument("--weight-decay", type=float, default=0.1)
    ap.add_argument("--eval-every", type=int, default=250)
    ap.add_argument("--dim", type=int, default=128)
    ap.add_argument("--n-layers", type=int, default=4)
    ap.add_argument("--n-heads", type=int, default=4)
    ap.add_argument("--hidden-dim", type=int, default=384)
    ap.add_argument("--max-seq-len", type=int, default=256)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    torch.manual_seed(args.seed)
    torch.set_num_threads(os.cpu_count() or 1)
    device = "cuda" if torch.cuda.is_available() else "cpu"

    raw = np.frombuffer(Path(args.data).read_bytes(), dtype=np.uint8)
    split = int(0.9 * len(raw))
    train_data, val_data = raw[:split], raw[split:]

    if args.init_from:
        ckpt = torch.load(args.init_from, map_location="cpu", weights_only=False)
        cfg = ModelConfig(**ckpt["config"])
        model = Transformer(cfg)
        model.load_state_dict(ckpt["model"])
        print(f"fine-tuning from {args.init_from}")
    else:
        cfg = ModelConfig(dim=args.dim, n_layers=args.n_layers, n_heads=args.n_heads,
                          hidden_dim=args.hidden_dim, max_seq_len=args.max_seq_len)
        model = Transformer(cfg)
    assert args.seq_len <= cfg.max_seq_len
    model.to(device)
    print(f"{model.num_parameters():,} params | {len(train_data):,} train bytes | device={device}")

    decay = [p for p in model.parameters() if p.dim() >= 2]
    no_decay = [p for p in model.parameters() if p.dim() < 2]
    opt = torch.optim.AdamW(
        [{"params": decay, "weight_decay": args.weight_decay}, {"params": no_decay, "weight_decay": 0.0}],
        lr=args.lr, betas=(0.9, 0.95),
    )

    def lr_at(step: int) -> float:
        if step < args.warmup:
            return args.lr * (step + 1) / args.warmup
        progress = (step - args.warmup) / max(1, args.steps - args.warmup)
        return 0.1 * args.lr + 0.9 * args.lr * 0.5 * (1 + math.cos(math.pi * progress))

    history = []
    initial_val = estimate_loss(model, val_data, args.batch_size, args.seq_len)
    print(f"step 0 | val loss {initial_val:.4f}")
    history.append({"step": 0, "val_loss": initial_val})
    best_val, best_step = initial_val, 0
    best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

    gen = torch.Generator().manual_seed(args.seed)
    t0 = time.time()
    for step in range(1, args.steps + 1):
        for g in opt.param_groups:
            g["lr"] = lr_at(step)
        x, y = get_batch(train_data, args.batch_size, args.seq_len, gen)
        _, loss = model(x.to(device), y.to(device))
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        if step % args.eval_every == 0 or step == args.steps:
            val = estimate_loss(model, val_data, args.batch_size, args.seq_len)
            history.append({"step": step, "train_loss": loss.item(), "val_loss": val})
            print(f"step {step} | train loss {loss.item():.4f} | val loss {val:.4f} | {time.time() - t0:.0f}s")
            if val < best_val:  # keep the best checkpoint (early stopping against overfitting)
                best_val, best_step = val, step
                best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    torch.save({"config": cfg.to_dict(), "model": best_state, "history": history,
                "best_step": best_step, "best_val_loss": best_val}, args.out)
    Path(args.out).with_suffix(".json").write_text(json.dumps(history, indent=2))
    print(f"saved {args.out} (best val loss {best_val:.4f} at step {best_step})")


if __name__ == "__main__":
    main()
