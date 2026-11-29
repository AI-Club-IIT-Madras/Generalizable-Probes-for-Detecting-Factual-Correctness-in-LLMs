"""
data.py — Activation pre-loading and caching
==============================================
"""

from __future__ import annotations

import os
import glob
from typing import Dict, Optional, Tuple, List

import torch as t
from torch.utils.data import TensorDataset
from tqdm import tqdm

from config import ProbeConfig

LayerSplit = Tuple[int, str]
ActivationCache = Dict[LayerSplit, TensorDataset]


def preload_all_activations(cfg: ProbeConfig) -> ActivationCache:
    cache: ActivationCache = {}
    skipped: list[int] = []

    print(f"\n[data] Pre-loading activations for {len(cfg.layers)} layers …")
    print(f"       train datasets : {cfg.train_datasets}")
    print(f"       val   datasets : {cfg.val_datasets}\n")

    for layer in tqdm(cfg.layers, desc="Loading layers"):
        train_ds = _load_layer_datasets(cfg, cfg.train_datasets, layer, split_name="train")
        val_ds   = _load_layer_datasets(cfg, cfg.val_datasets, layer, split_name="val")

        if train_ds is None or val_ds is None:
            tqdm.write(f"[data] WARNING  layer {layer}: missing train or val data, skipping.")
            skipped.append(layer)
            continue

        cache[(layer, "train")] = train_ds
        cache[(layer, "val")]   = val_ds

    loaded = len(cfg.layers) - len(skipped)
    print(f"\n[data] Loaded {loaded}/{len(cfg.layers)} layers successfully.")
    
    # User requirement: Print layers for which probes are trained / missed
    if skipped:
        print(f"[data] Skipped layers (missing data): {skipped}")
    trained_layers = sorted(list(set(cfg.layers) - set(skipped)))
    print(f"[data] Probes will be trained for layers: {trained_layers}")
        
    _report_memory_usage(cache, cfg)
    return cache


def _load_layer_datasets(cfg: ProbeConfig, datasets: List[str], layer: int, split_name: str) -> Optional[TensorDataset]:
    all_x = []
    all_y = []
    
    total_files = 0
    actual_datasets_used = set()
    expected_dim = None
    
    for dataset in datasets:
        # Check if dataset is a direct exact path, otherwise default to base_dir/dataset
        target_dir = dataset if os.path.exists(dataset) else os.path.join(cfg.base_dir, dataset)
        
        pattern = os.path.join(target_dir, cfg.activation_filename_template.format(layer=layer))
        found_files = glob.glob(pattern)
        
        # If files aren't found directly, try searching inside subdirectories (recursive fallback)
        if not found_files:
            pattern = os.path.join(target_dir, "**", cfg.activation_filename_template.format(layer=layer))
            found_files = glob.glob(pattern, recursive=True)
                
        if not found_files:
            continue
            
        total_files += len(found_files)
        actual_datasets_used.add(dataset)
        
        for p in found_files:
            try:
                obj = t.load(p, map_location="cpu", weights_only=False)
            except Exception as exc:
                tqdm.write(f"[data] ERROR loading {p}: {exc}")
                continue
                
            if "activations" in obj and "labels" in obj:
                x = obj["activations"]
                y = obj["labels"]
            else:
                # fallback for generic datasets
                if isinstance(obj, TensorDataset):
                    x, y = obj.tensors
                elif isinstance(obj, (list, tuple)) and len(obj) == 2:
                    x, y = obj
                elif isinstance(obj, dict) and "x" in obj and "y" in obj:
                    x, y = obj["x"], obj["y"]
                else:
                    tqdm.write(f"[data] ERROR: unrecognised file format in {p} ({type(obj)})")
                    continue
            
            # User requirement: Dummy test case for shape mismatches
            if x.dim() != 2:
                tqdm.write(f"[data] WARNING shape mismatch in {p}: "
                           f"activations must be 2D, got {x.dim()}D")
                continue
            
            if expected_dim is None:
                expected_dim = x.shape[1]
            elif x.shape[1] != expected_dim:
                tqdm.write(f"[data] WARNING shape mismatch in {p}: "
                           f"activations dim {x.shape[1]} != expected_dim {expected_dim}")
                continue
                
            x = x.to(dtype=t.float32)
            y = y.to(dtype=t.float32)
            if y.dim() == 1:
                y = y.unsqueeze(1)
                
            all_x.append(x)
            all_y.append(y)
            
    if not all_x:
        return None
        
    final_x = t.cat(all_x, dim=0)
    final_y = t.cat(all_y, dim=0)

    tqdm.write(f"[{split_name} L{layer}] Selected from {total_files} .pt files across datasets {list(actual_datasets_used)}. Total samples: {final_x.shape[0]}")
    
    if cfg.use_svd:
        svd_path = os.path.join(cfg.output_dir, "svd_bases", f"{cfg.model_name_safe()}_layer_{layer}_svd_{cfg.svd_dim}.pt")
        if not os.path.exists(svd_path):
            tqdm.write(f"[{split_name} L{layer}] ERROR: use_svd=True but basis not found at {svd_path}. Skipping.")
            return None
        
        V_k = t.load(svd_path, map_location="cpu", weights_only=False) # shape [d, k]
        
        final_x_float = final_x.float()
        V_k_float = V_k.float()
        
        final_x = t.matmul(final_x_float, V_k_float) 
        tqdm.write(f"[{split_name} L{layer}] Projected via SVD. New Dim: {final_x.shape[1]}")

    if not cfg.preload_to_gpu:
        if t.cuda.is_available():
            final_x = final_x.pin_memory()
            final_y = final_y.pin_memory()
    else:
        device = t.device(cfg.device)
        final_x = final_x.to(device, non_blocking=True)
        final_y = final_y.to(device, non_blocking=True)
        
    return TensorDataset(final_x, final_y)


def get_datasets(cache: ActivationCache, layer: int) -> Optional[Tuple[TensorDataset, TensorDataset]]:
    train_ds = cache.get((layer, "train"))
    val_ds   = cache.get((layer, "val"))
    if train_ds is None or val_ds is None:
        return None
    return train_ds, val_ds


def _report_memory_usage(cache: ActivationCache, cfg: ProbeConfig) -> None:
    total_bytes = sum(sum(tensor.nbytes for tensor in ds.tensors) for ds in cache.values())
    total_gb = total_bytes / (1024 ** 3)
    location = "GPU VRAM" if cfg.preload_to_gpu else "pinned CPU RAM"
    print(f"[data] Total activation cache size: {total_gb:.2f} GB ({location})")
