#!/usr/bin/env bash
# =============================================================================
# 06_shap.sh  –  SHAP Analysis for Nonlinear Truth Probes
# =============================================================================

MODEL_REPO="google-gemma-2-2b-it"
PROBE_DIR="/home/jl_fs/best_models"

# --- balanced train acts used as SHAP background ---
TRAIN_ACTS_DIR="/home/jl_fs/gemma-2-2b-it/true_false/activations/gemma-2-2b-it-balanced"

# --- test split: True/False activations ---
TF_TEST_ACTS_DIR="/home/jl_fs/gemma-2-2b-it/test_tf/activations/gemma-2-2b-it"

# --- test split: EOS activations ---
EOS_TEST_ACTS_DIR="/home/jl_fs/gemma-2-2b-it/test_eos/activations/gemma-2-2b-it/eos"

# --- layers to analyse ---
LAYERS="13 14 15"

# --- SHAP knobs ---
N_BACKGROUND=200
SHAP_BATCH=128
SAMPLE_SIZES="10 100 500 1000 5000"

# =============================================================================
# A)  T/F probes -> T/F test acts   (scaling + four_class)
# =============================================================================
echo "=== [A] SHAP on T/F test activations (scaling + four_class) ==="
python ../src/shap_pipeline.py \
    --probe_dirs        "$PROBE_DIR"         \
    --train_acts_dir    "$TRAIN_ACTS_DIR"    \
    --test_tf_acts_dir  "$TF_TEST_ACTS_DIR"  \
    --output_dir        shap_results_tf      \
    --model_name        "$MODEL_REPO"        \
    --layers            $LAYERS              \
    --background_size   $N_BACKGROUND        \
    --shap_batch_size   $SHAP_BATCH          \
    --sample_sizes      $SAMPLE_SIZES        \
    --analyses          scaling four_class   \
    --unique_only

# =============================================================================
# B)  Same T/F probes -> EOS test acts   (scaling only)
# =============================================================================
echo ""
echo "=== [B] SHAP on EOS test activations (scaling only) ==="
python ../src/shap_pipeline.py \
    --probe_dirs         "$PROBE_DIR"          \
    --train_acts_dir     "$TRAIN_ACTS_DIR"     \
    --test_eos_acts_dir  "$EOS_TEST_ACTS_DIR"  \
    --output_dir         shap_results_eos      \
    --model_name         "$MODEL_REPO"         \
    --layers             $LAYERS               \
    --background_size    $N_BACKGROUND         \
    --shap_batch_size    $SHAP_BATCH           \
    --sample_sizes       $SAMPLE_SIZES         \
    --analyses           scaling               \
    --unique_only

echo ""
echo "Done. Results in ./shap_results_tf/ and ./shap_results_eos/"
