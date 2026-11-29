#!/usr/bin/env bash

# This script runs the 'svd' stage to compute global PCA/SVD matrices
# for dimensionality reduction on the collected activations.

DATASET_PATH="../data/triviaqa.csv"
MODEL_REPO="google/gemma-2-2b-it"
PROBE_OUTPUT_DIR="current_run"
SVD_DIM=576

# Provide a space-separated list of layer indices to compute SVD on
SVD_LAYERS="10 12 14 16 18 20 22 24"

echo "Starting SVD computation ($SVD_DIM dims)..."

python ../src/complete_pipeline.py \
    --stage svd \
    --dataset_path "$DATASET_PATH" \
    --model_repo_id "$MODEL_REPO" \
    --probe_output_dir "$PROBE_OUTPUT_DIR" \
    --svd_dim $SVD_DIM \
    --svd_layers $SVD_LAYERS

echo "Finished SVD computations."
