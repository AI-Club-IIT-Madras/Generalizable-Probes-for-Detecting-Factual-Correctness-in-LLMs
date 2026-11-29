# Parallel Probing Pipeline

A high-performance pipeline for training multi-layer perceptrons (probes) to perform binary classification on intermediate model activations (e.g., Gemma-2, Llama-3). 

This repository leverages **Optuna** for smart hyperparameter optimization (Bayesian TPE) and handles rapid activation loading, dynamic network scaling, and optional Singular Value Decomposition (SVD) dimensionality reduction.

---

## Architecture & Logic Flow

1. **`data.py` - Parallel Activation Caching**
   The dataloader intelligently groups unorganized `.pt` files matching a target model into a centralized memory cache. For example, it recursively searches `base_dir/true_false/activations/gemma-2-2b-it/layer_10_*.pt`. It dynamically extracts tensor sizes, allowing the models to size themselves without hard-coded configuration mappings.

   *SVD Projection Target:* If enabled, `data.py` will automatically intercept massive raw embeddings on-the-fly and mathematically project them into smaller orthogonal bounds (using saved `V` basis vectors) prior to assigning them to GPU memory buffers.

2. **`model.py` - Neural Architecture Factory**
   We define probing architectures using a dynamic factory pattern. Depending on the `input_dim` of your extracted activations, layer sizes mathematically auto-scale. Available models: `linear`, `mlp1`, `mlp2`, `mlp3`, and a highly-specific `custom` variant (`input_dim -> 512 -> 64 -> 64 -> 16 -> 1`).

3. **`train.py` & `sweep.py` - Optuna Execution Engine**
   Instead of iterating brute-force grids, we use **Optuna (Tree-structured Parzen Estimator)** to quickly navigate to mathematically optimal configurations. `sweep.py` sequentially moves layer-by-layer, deploying multi-threaded parallel testing inside each layer (dictated by `--n_workers`) to quickly navigate hyperparameter combinations. `train.py` executes these, prioritizing convergence towards high **Validation AUROC**.

---

## Step-by-Step Usage Guide

### 1. Structure Your Data
We expect pre-extracted PyTorch `.pt` datasets (containing `activations` and `labels` keys) to be situated systematically.
```text
{base_dir}/
    {dataset_name}/
        activations/
            {model_name}/
                layer_0_*.pt
                layer_1balanced.pt
                ...
```

### 2. Configure Settings
You can permanently adjust variables inside `config.py` (like adding your WandB entity) or deploy arguments strictly via the CLI tool. 

### 3. (Optional) Compute SVD Basis Matrix
If you want to train memory-efficient probes over reduced SVD space, you first need to generate orthogonal basis vectors across your training splits. Use the standalone SVD extractor.

```bash
python compute_svd.py \
    --base_dir jl_fs \
    --model_name gemma-2-2b-it \
    --train_datasets true_false \
    --layers 10 11 12 \
    --svd_dim 576
```
This isolates the train subset, scales out a Truncated SVD, and stores the $V^T$ components into `./svd_bases/...`.

### 4. Run the Optuna Training Sweep
Launch `run_sweep.py` across your target layers. **If you computed SVDs in Step 3, simply append `--use_svd`** and specify `--svd_dim`.

```bash
# Example: Non-SVD Default Execution
python run_sweep.py \
    --base_dir jl_fs \
    --model_name gemma-2-2b-it \
    --train_datasets true_false \
    --val_datasets val_true_false val_eos \
    --layers 10 11 12 \
    --probe_types custom mlp2 \
    --n_trials 30 \
    --n_workers 4 

# Example: SVD-Projected Execution
python run_sweep.py \
    --base_dir jl_fs \
    --model_name gemma-2-2b-it \
    --train_datasets true_false \
    --layers 10 11 \
    --use_svd --svd_dim 576 \
    --n_workers 4
```

*(You can also use the default shell script `experiments.sh` to trigger exhaustive parameter groupings quickly without manual CLI typing)*

---

## Outputs & Checkpoints
Everything saves cleanly to the root `--output_dir` (default is current folder) containing:
- `probe_results.json`: Complete dictionary metrics encompassing AUROC, Precision, Recall, and Accuracy mappings alongside exact configurations per successful trial.
- `best_models/`: The direct `.pt` PyTorch weight serializations of the single highly-optimal Probe architecture for every assessed layer.
- `runs/`: TensorBoard plotting metrics. WandB simultaneously connects to remote servers natively.
