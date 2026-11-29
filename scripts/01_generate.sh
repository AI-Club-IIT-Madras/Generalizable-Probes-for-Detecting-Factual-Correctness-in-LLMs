#!/usr/bin/env bash

# This script runs the 'generate' stage of the probing pipeline.
# It reads a dataset and samples multiple generation responses per statement.

DATASET_PATH="../data/raw_datasets/triviaqa_train_20k.csv"
MODEL_REPO="google/gemma-2-2b-it"
PROBE_OUTPUT_DIR="current_run"
NUM_GENERATIONS=32
MAX_NEW_TOKENS=64

echo "Starting text generation..."

python ../src/complete_pipeline.py \
    --stage generate \
    --dataset_path "$DATASET_PATH" \
    --model_repo_id "$MODEL_REPO" \
    --probe_output_dir "$PROBE_OUTPUT_DIR" \
    --num_generations $NUM_GENERATIONS \
    --max_new_tokens $MAX_NEW_TOKENS \
    --gen_batch_size 1 \
    --start_index 0 \
    --end_index 100

echo "Finished generating text."
