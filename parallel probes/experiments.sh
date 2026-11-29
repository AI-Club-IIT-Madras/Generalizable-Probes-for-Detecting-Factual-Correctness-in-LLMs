#!/bin/bash
# Shell script to run hyperparameter sweeps on parallel probes

# Default arguments
BASE_DIR="jl_fs"
MODEL="gemma-2-2b-it"
TRAIN_DATA="true_false"
VAL_DATA="val_true_false"
# EVAL_DATA="popqa_eos test_eos test_tf halueval_eos"

# Specify layers, lrs, batch sizes, and seeds for the sweep
# i m not entirely sure if these are going in as sweep grid search space or not
LAYERS=$(seq 0 39 | tr '\n' ' ')
LRS="0.001 0.0001"
BATCH_SIZES="128 256"
SEED=42

OUTPUT_DIR="./results/${MODEL}_sweep"
mkdir -p ${OUTPUT_DIR}

echo "Running full hyperparameter sweep for ${MODEL}..."

python run_sweep.py \
    --base_dir "${BASE_DIR}" \
    --model_name "${MODEL}" \
    --train_datasets ${TRAIN_DATA} \
    --val_datasets ${VAL_DATA} \
    --layers ${LAYERS} \
    --lrs ${LRS} \
    --batch_sizes ${BATCH_SIZES} \
    --seed ${SEED} \
    --output_dir "${OUTPUT_DIR}" \
    --n_workers 8 \
    --num_epochs 50 \
    --patience 10

echo "Sweep completed! Results saved to ${OUTPUT_DIR}/probe_results.csv"
