#!/usr/bin/env bash

# This script runs the 'activate' stage to capture internal hidden states.
# Relies on generation cache created in the previous stage.

DATASET_PATH="nonlinear-factual-correctness/data/raw_datasets/triviaqa_train_20k.csv"
MODEL_REPO="google/gemma-2-2b-it"
PROBE_OUTPUT_DIR="jl_fs/gemma-2-2b-it-acts"
GENERATIONS_DIR="$PROBE_OUTPUT_DIR/generations"
GENERATIONS_FILE="gemma-unique-completions-20k.json"
ACTIVATION_TYPE="3_pos" # Options: true_false, eos

echo "Starting activation collection for $ACTIVATION_TYPE..."

python nonlinear-factual-correctness/src/complete_pipeline.py \
    --stage activate \
    --dataset_path "$DATASET_PATH" \
    --model_repo_id "$MODEL_REPO" \
    --probe_output_dir "$PROBE_OUTPUT_DIR" \
    --generations_dir "$GENERATIONS_DIR" \
    --generations_file "$GENERATIONS_FILE" \
    --activation_type "$ACTIVATION_TYPE" \
    --layers -1 \
    --gen_batch_size 1 \
    --start_index 0 \
    --end_index 20000

echo "Finished collecting activations."
