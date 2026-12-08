#!/usr/bin/env bash
# Build, run every test and benchmark this machine supports, and save the logs as evidence.
#
#   scripts/collect_evidence.sh            # tests + benchmarks (uses existing checkpoint if present)
#   scripts/collect_evidence.sh --train    # also run the full data -> pretrain -> fine-tune pipeline
#
# Output: evidence/<machine-tag>/  (SUMMARY.md, environment.txt, *.log, *.json, pytest.xml)
# Env overrides: PYTHON (default python3), CMAKE (default cmake), TAG (output folder name).
set -uo pipefail
cd "$(dirname "$0")/.."
export PYTHONUNBUFFERED=1
PY="${PYTHON:-python3}"
CMAKE="${CMAKE:-cmake}"
TRAIN=0
[[ "${1:-}" == "--train" ]] && TRAIN=1

HAS_GPU=0
if command -v nvidia-smi >/dev/null && nvidia-smi -L >/dev/null 2>&1 &&
   "$PY" -c "import torch, sys; sys.exit(0 if torch.cuda.is_available() else 1)" 2>/dev/null; then
    HAS_GPU=1
    DEVICE=$(nvidia-smi --query-gpu=name --format=csv,noheader | head -1)
else
    DEVICE=$(lscpu 2>/dev/null | sed -n 's/^Model name:[[:space:]]*//p' | head -1)
fi
TAG="${TAG:-$(echo "${DEVICE:-unknown}" | tr -cs 'A-Za-z0-9' '_' | sed 's/_$//')_$(date +%Y%m%d)}"
OUT="evidence/$TAG"
mkdir -p "$OUT"
echo "Writing evidence to $OUT"

# ---- environment ----
{
    echo "date:        $(date -u '+%Y-%m-%d %H:%M:%S UTC')"
    echo "git commit:  $(git rev-parse HEAD 2>/dev/null)$(git diff --quiet 2>/dev/null || echo ' (uncommitted changes)')"
    echo "os:          $(uname -srm)"
    echo "cpu:         $(lscpu 2>/dev/null | sed -n 's/^Model name:[[:space:]]*//p' | head -1) ($(nproc) threads)"
    echo "compiler:    $(c++ --version 2>/dev/null | head -1)"
    echo "python:      $("$PY" --version 2>&1)"
    echo "torch:       $("$PY" -c 'import torch; print(torch.__version__, "cuda", torch.version.cuda)' 2>&1)"
    if [[ $HAS_GPU == 1 ]]; then
        echo "gpu:         $(nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader)"
        echo "nvcc:        $(nvcc --version 2>/dev/null | tail -1)"
    else
        echo "gpu:         none (CUDA tests and attention benchmark skipped)"
    fi
} | tee "$OUT/environment.txt"

STATUS=()
step() {  # step <name> <logfile> <command...>
    local name=$1 log=$2
    shift 2
    echo -e "\n==== $name ===="
    "$@" 2>&1 | tee "$OUT/$log"
    local rc=${PIPESTATUS[0]}
    if [[ $rc == 0 ]]; then STATUS+=("| $name | pass | \`$log\` |")
    else STATUS+=("| $name | **FAIL (exit $rc)** | \`$log\` |"); fi
    return "$rc"
}

# ---- pipeline ----
if [[ $TRAIN == 1 ]]; then
    step "Download data" data.log "$PY" tools/prepare_data.py
    step "Pretrain (Shakespeare)" pretrain.log "$PY" tools/train.py --data data/shakespeare.txt \
        --out checkpoints/pretrained.pt --steps "${PRETRAIN_STEPS:-2000}"
    step "Fine-tune (Alice)" finetune.log "$PY" tools/train.py --data data/alice.txt \
        --init-from checkpoints/pretrained.pt --out checkpoints/finetuned.pt \
        --steps "${FINETUNE_STEPS:-400}" --lr 3e-4 --warmup 50 --eval-every 50 --seq-len 256 --batch-size 16
    step "Export to safetensors" export.log "$PY" tools/export_model.py checkpoints/finetuned.pt \
        checkpoints/model.safetensors
    cp checkpoints/*.json "$OUT/" 2>/dev/null
fi

step "Build (CMake)" build.log bash -c "'$CMAKE' -S . -B build -DCMAKE_BUILD_TYPE=Release && '$CMAKE' --build build -j$(nproc)"
step "C++ unit tests" cpp_tests.log ./build/test_engine
step "Python tests (parity + CUDA)" pytest.log "$PY" -m pytest tests -v -p no:cacheprovider \
    --junitxml="$OUT/pytest.xml"

MODEL=checkpoints/model.safetensors
if [[ -f $MODEL ]]; then
    gen() {
        for p in "Alice was" "The Queen said" "ROMEO:"; do
            echo "---- prompt: \"$p\" (temp 0.8, top-k 40, seed 1) ----"
            ./build/run_model "$MODEL" --prompt "$p" --steps 200 --temp 0.8 --top-k 40 --seed 1 || return 1
            echo
        done
    }
    step "Text generation (C++ engine)" samples.log gen
    step "KV-cache decode benchmark (CPU)" decode_bench.log "$PY" bench/bench_decode.py --model "$MODEL"
    cp bench/results/decode_cpu.json "$OUT/" 2>/dev/null
else
    STATUS+=("| Text generation / decode benchmark | skipped (no $MODEL; rerun with --train) | |")
fi

if [[ $HAS_GPU == 1 ]]; then
    step "CUDA attention benchmark vs PyTorch" attention_bench.log "$PY" bench/bench_attention.py \
        --lengths 512 1024 2048
    cp bench/results/attention_*.json "$OUT/" 2>/dev/null
else
    STATUS+=("| CUDA attention benchmark | skipped (no GPU) | |")
fi

# ---- summary ----
{
    echo "# Evidence: $DEVICE"
    echo
    echo '```'
    cat "$OUT/environment.txt"
    echo '```'
    echo
    echo "| Step | Result | Log |"
    echo "|---|---|---|"
    printf '%s\n' "${STATUS[@]}"
    echo
    echo "**C++ tests:** $(tail -1 "$OUT/cpp_tests.log" 2>/dev/null)  "
    echo "**Python tests:** $(grep -E '^=+ .*(passed|failed).* =+$' "$OUT/pytest.log" 2>/dev/null | tail -1 | tr -d '=')"
    if [[ -f $OUT/attention_bench.log ]]; then
        echo
        echo "## CUDA attention vs PyTorch"
        echo
        grep -E '^GPU:' "$OUT/attention_bench.log"
        echo
        grep -E '^\|' "$OUT/attention_bench.log"
    fi
    if [[ -f $OUT/decode_bench.log ]]; then
        echo
        echo "## KV cache vs full recompute (C++ engine, CPU)"
        echo
        grep -E '^\|' "$OUT/decode_bench.log"
    fi
    if [[ -f $OUT/finetune.log ]]; then
        echo
        echo "## Training"
        echo
        echo '```'
        grep -E '^(step|saved)' "$OUT/pretrain.log" | sed 's/^/pretrain  /'
        grep -E '^(step|saved)' "$OUT/finetune.log" | sed 's/^/finetune  /'
        echo '```'
    fi
    if [[ -f $OUT/samples.log ]]; then
        echo
        echo "## Generation samples"
        echo
        echo '```'
        cat "$OUT/samples.log"
        echo '```'
    fi
} > "$OUT/SUMMARY.md"

echo -e "\nDone. Summary: $OUT/SUMMARY.md"
printf '%s\n' "${STATUS[@]}"
! printf '%s\n' "${STATUS[@]}" | grep -q FAIL
