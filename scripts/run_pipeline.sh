#!/usr/bin/env bash
# End-to-end: download data -> pretrain -> fine-tune -> export -> build -> generate.
# Usage: scripts/run_pipeline.sh   (set PYTHON / CMAKE to override interpreters)
set -euo pipefail
cd "$(dirname "$0")/.."
PY="${PYTHON:-python3}"
export PYTHONUNBUFFERED=1  # stream training progress instead of buffering it
PRETRAIN_STEPS="${PRETRAIN_STEPS:-2000}"
FINETUNE_STEPS="${FINETUNE_STEPS:-400}"

"$PY" tools/prepare_data.py
"$PY" tools/train.py --data data/shakespeare.txt --out checkpoints/pretrained.pt --steps "$PRETRAIN_STEPS"
"$PY" tools/train.py --data data/alice.txt --init-from checkpoints/pretrained.pt \
    --out checkpoints/finetuned.pt --steps "$FINETUNE_STEPS" --lr 3e-4 --warmup 50 --eval-every 50 \
    --seq-len 256 --batch-size 16
"$PY" tools/export_model.py checkpoints/finetuned.pt checkpoints/model.safetensors

./build.sh
./build/run_model checkpoints/model.safetensors --prompt "Alice was" --steps 300 --temp 0.8 --top-k 40
