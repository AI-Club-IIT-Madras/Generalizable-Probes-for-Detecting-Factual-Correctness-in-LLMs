"""
compute_svd.py — Calculates and caches SVD right singular vectors across training layers.
========================================================================================
"""

import os
import torch as t

from run_sweep import build_parser, args_to_config
from data import preload_all_activations, get_datasets

def main():
    parser = build_parser()
    args = parser.parse_args()
    
    # We must enforce use_svd = False here so preload_all_activations doesn't attempt 
    # to load the very identical SVD basis we are trying to create.
    args.use_svd = False 
    
    cfg = args_to_config(args)
    
    out_dir = os.path.join(cfg.output_dir, "svd_bases")
    os.makedirs(out_dir, exist_ok=True)
    
    print("\n" + "=" * 60)
    print("SVD BASIS COMPUTATION")
    print("=" * 60)
    print(f"  model_name      : {cfg.model_name}")
    print(f"  train_datasets  : {cfg.train_datasets}")
    print(f"  svd_dim         : {cfg.svd_dim}")
    print(f"  layers          : len={len(cfg.layers)}")
    print("=" * 60 + "\n")

    cache = preload_all_activations(cfg)
    if not cache:
        print("[compute_svd] ERROR: No activation files found. Check your paths.")
        return

    for layer in cfg.layers:
        datasets = get_datasets(cache, layer)
        if datasets is None:
            continue
            
        train_ds, _ = datasets
        X = train_ds.tensors[0] 
        
        print(f"[Layer {layer}] Computing SVD on shape {X.shape} ...")
        
        X_float = X.float()
        
        # Use GPU-accelerated randomized SVD (much faster than full SVD for top-k)
        X_gpu = X.float().cuda()
        U, S, V = t.pca_lowrank(X_gpu, q=cfg.svd_dim, niter=5, center=False)
        top_k = V.cpu()  # [d, svd_dim]
        del X_gpu, U, S, V
        t.cuda.empty_cache()
        
        svd_path = os.path.join(out_dir, f"{cfg.model_name_safe()}_layer_{layer}_svd_{cfg.svd_dim}.pt")
        t.save(top_k, svd_path)
        print(f"[Layer {layer}] Saved SVD projection basis {top_k.shape} -> {svd_path}")

if __name__ == "__main__":
    main()
