"""
sweep.py — Parallel probe sweep orchestrator (H100-optimized)
==============================================================
"""

from __future__ import annotations

import os
import json
import shutil
import tempfile
import threading
from typing import List

import torch as t
from tqdm import tqdm
import optuna

from config import ProbeConfig
from data import ActivationCache, get_datasets
from train import ProbeResult, train_probe


def tune_layer_optuna(layer: int, seed: int, cfg: ProbeConfig, cache: ActivationCache) -> dict:
    """Run Optuna study for a single layer and seed utilizing multithreading."""
    
    data = get_datasets(cache, layer)
    if data is None:
        print(f"[sweep] Layer {layer} has no data in cache. Skipping.")
        return {}

    train_ds, val_ds = data
    device = t.device(cfg.device)

    # ── Per-layer GPU preload ──────────────────────────────────────
    # Move just this layer's data to GPU for the duration of the sweep,
    # then free it. This eliminates PCIe transfers during training.
    train_x = train_ds.tensors[0].to(device, non_blocking=True)
    train_y = train_ds.tensors[1].to(device, non_blocking=True)
    val_x   = val_ds.tensors[0].to(device, non_blocking=True)
    val_y   = val_ds.tensors[1].to(device, non_blocking=True)
    if t.cuda.is_available():
        t.cuda.synchronize()

    print(f"\n{'='*60}\n  Tuning Layer {layer} (Seed {seed}) | {cfg.n_trials} trials | {cfg.n_workers} threads\n{'='*60}")
    
    streams = [t.cuda.Stream(device=device) for _ in range(cfg.n_workers)] if t.cuda.is_available() else []

    thread_local = threading.local()
    stream_counter = 0
    stream_lock = threading.Lock()

    def assign_stream():
        nonlocal stream_counter
        if not streams: return None
        with stream_lock:
            idx = stream_counter % cfg.n_workers
            stream_counter += 1
        return streams[idx]

    # Temp directory for trial model states (avoid storing in Optuna user_attrs)
    trial_dir = tempfile.mkdtemp(prefix=f"optuna_L{layer}_S{seed}_")

    # Use TPESampler and MedianPruner
    study = optuna.create_study(
        study_name=f"{cfg.model_name_safe()}_layer_{layer}_seed_{seed}",
        direction="maximize",
        sampler=optuna.samplers.TPESampler(seed=seed),
        pruner=optuna.pruners.MedianPruner(n_startup_trials=5, n_warmup_steps=10),
    )

    def objective(trial: optuna.Trial) -> float:
        if not hasattr(thread_local, "stream"):
            thread_local.stream = assign_stream()
            if thread_local.stream is not None:
                t.cuda.set_device(device)

        # Optuna defines the hyperparameters! 
        #removed the hardcoding here
        probe_type = trial.suggest_categorical("probe_type", cfg.probe_types)
        lr = trial.suggest_categorical("lr", cfg.lrs)
        batch_size = trial.suggest_categorical("batch_size", cfg.batch_sizes)
        
        result = train_probe(
            probe_type=probe_type,
            layer=layer,
            seed=seed,
            lr=lr,
            batch_size=batch_size,
            train_x=train_x,
            train_y=train_y,
            val_x=val_x,
            val_y=val_y,
            cfg=cfg,
            cuda_stream=getattr(thread_local, "stream", None),
            optuna_trial=trial
        )
        
        if result.error:
            raise RuntimeError(result.error)

        # Save model state to disk (not Optuna user_attrs) to avoid memory leak
        if result.best_model_state is not None:
            state_path = os.path.join(trial_dir, f"trial_{trial.number}.pt")
            t.save(result.best_model_state, state_path)
            trial.set_user_attr("model_path", state_path)
        
        trial.set_user_attr("best_val_auc", result.best_val_auc)
        trial.set_user_attr("probe_type", probe_type)

        return result.best_val_auc

    # Run optimization using threads within this layer
    study.optimize(
        objective, 
        n_trials=cfg.n_trials, 
        n_jobs=cfg.n_workers,
        show_progress_bar=True,
        catch=(RuntimeError,)
    )

    # ── Save best model ────────────────────────────────────────────
    completed = [tr for tr in study.trials if tr.state == optuna.trial.TrialState.COMPLETE]
    if not completed:
        print(f"\n  [Layer {layer}] WARNING: No trials completed (all pruned or failed).")
        del train_x, train_y, val_x, val_y
        if t.cuda.is_available():
            t.cuda.empty_cache()
        shutil.rmtree(trial_dir, ignore_errors=True)
        return {}

    best = study.best_trial
    print(f"\n  [Layer {layer}] Best val AUC: {best.value:.4f}")
    print(f"  Best params: {best.params}")

    folder_name = "svd_best_models" if cfg.use_svd else "best_models"
    out_dir = os.path.join(cfg.output_dir, folder_name)
    os.makedirs(out_dir, exist_ok=True)
    
    probe_type = best.user_attrs.get("probe_type", "unknown")
    probe_path = os.path.join(out_dir, f"{cfg.model_name_safe()}_{probe_type}_layer_{layer}_seed_{seed}.pt")
    
    trial_model_path = best.user_attrs.get("model_path")
    if trial_model_path and os.path.exists(trial_model_path):
        shutil.copy2(trial_model_path, probe_path)

    # Cleanup trial temp files
    shutil.rmtree(trial_dir, ignore_errors=True)

    # Free GPU memory for this layer
    del train_x, train_y, val_x, val_y
    if t.cuda.is_available():
        t.cuda.empty_cache()

    return {
        "layer": layer,
        "seed": seed,
        "probe_type": probe_type,
        "best_val_auc": best.value,
        "best_params": best.params,
        "probe_path": probe_path,
        "n_trials_completed": len(completed)
    }

def run_sweep(cfg: ProbeConfig, cache: ActivationCache) -> List[dict]:
    optuna.logging.set_verbosity(optuna.logging.WARNING)
    all_results = []
    
    for layer in cfg.layers:
        result = tune_layer_optuna(layer, cfg.seed, cfg, cache)
        if result:
            all_results.append(result)

    return all_results

def save_results_json(results: List[dict], path: str) -> None:
    os.makedirs(os.path.dirname(os.path.abspath(path)) or ".", exist_ok=True)
    with open(path, "w") as f:
        json.dump(results, f, indent=4)
    print(f"[sweep] Optuna aggregated results saved → {path}")
