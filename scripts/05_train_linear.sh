#!/usr/bin/env bash
set -euo pipefail

MODEL_REPO="Qwen/Qwen2.5-3B-Instruct"
PROBE_OUTPUT_DIR="/home/jl_fs/"
TRAIN_LAYERS="-1"
EXTRA_FLAGS=()

# ── Activation paths per position (fill these in) ──────────────────────
# Each position needs a train and val activations directory.

declare -A TRAIN_ACT_DIRS
declare -A VAL_ACT_DIRS

TRAIN_ACT_DIRS[tf]="/home/jl_fs/qwen-2.5-3b/qwen-2.5-3b/true_false/activations/qwen-2.5-3b-balanced"
VAL_ACT_DIRS[tf]="/home/jl_fs/qwen-2.5-3b/qwen-2.5-3b/val_true_false/activations/qwen-2.5-3b-balanced"

TRAIN_ACT_DIRS[eos]="/home/jl_fs/qwen-2.5-3b/eos_all_pos/activations/Qwen2.5-3B-Instruct_balanced"
VAL_ACT_DIRS[eos]="/home/jl_fs/qwen-2.5-3b/qwen-2.5-3b/val_eos/activations/Qwen2.5-3B/eos"

# ── Loop: 3 methods × 2 positions = 6 runs ─────────────────────────────
METHODS=("logreg")
POSITIONS=("tf" "eos")

for position in "${POSITIONS[@]}"; do
    for method in "${METHODS[@]}"; do
        PROBES_SUBDIR="qwen-${position}-${method}-probes"

        echo "=============================================="
        echo "  Position: ${position} | Method: ${method}"
        echo "  Subdir:   ${PROBES_SUBDIR}"
        echo "  Train:    ${TRAIN_ACT_DIRS[$position]}"
        echo "  Val:      ${VAL_ACT_DIRS[$position]}"
        echo "=============================================="

        python ../src/train_linear_probes.py \
            --probe_output_dir "$PROBE_OUTPUT_DIR" \
            --probes_subdir "$PROBES_SUBDIR" \
            --train_activations_dir "${TRAIN_ACT_DIRS[$position]}" \
            --val_activations_dir "${VAL_ACT_DIRS[$position]}" \
            --model_name "$MODEL_REPO" \
            --train_layers $TRAIN_LAYERS \
            --methods "$method" \
            --max_iter 2000 \
            "${EXTRA_FLAGS[@]}"

        echo "Finished: ${position} / ${method}"
        echo ""
    done
done

echo "All 6 probe training runs complete."
