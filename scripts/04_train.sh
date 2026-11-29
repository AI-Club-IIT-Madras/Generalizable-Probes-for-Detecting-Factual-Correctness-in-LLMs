#!/usr/bin/env bash

# This script runs the 'train' stage to train a linear/MLP probe
# on top of the previously generated or projected activations.

DATASET_PATH="../data/triviaqa.csv"
MODEL_REPO="google/gemma-2-2b-it"
PROBE_OUTPUT_DIR="current_run"

# Toggle boolean flag --project if you want to train on SVD pre-projected activations
# Train layers must match the ones you collected or projected earlier.
TRAIN_LAYERS="10 12 14 16 18 20 22 24"

echo "Starting probing network training..."

python ../src/complete_pipeline.py \
    --stage train \
    --dataset_path "$DATASET_PATH" \
    --model_repo_id "$MODEL_REPO" \
    --probe_output_dir "$PROBE_OUTPUT_DIR" \
    --train_layers $TRAIN_LAYERS

echo "Finished training."
