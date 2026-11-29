"""
run_sweep.py — CLI entry point for the probe hyperparameter sweep
==================================================================
"""

from __future__ import annotations

import argparse
import os
import sys

from config import ProbeConfig
from data import preload_all_activations
from sweep import run_sweep, save_results_json

def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(formatter_class=argparse.ArgumentDefaultsHelpFormatter)

    path_g = parser.add_argument_group("Paths")
    path_g.add_argument("--base_dir", type=str, default="jl_fs")
    path_g.add_argument("--model_name", type=str, default="gemma-2-2b-it")
    path_g.add_argument("--train_datasets", type=str, nargs="+", default=["true_false"])
    path_g.add_argument("--val_datasets", type=str, nargs="+", default=["val_true_false"])
    #removed eval datasets here
    path_g.add_argument("--output_dir", type=str, default=".")
    
    svd_g = parser.add_argument_group("SVD Probes")
    svd_g.add_argument("--use_svd", action="store_true", default=False, help="Project activations using precomputed SVD basis.")
    svd_g.add_argument("--svd_dim", type=int, default=576, help="Dimensionality to reduce to if use_svd is active.")

    sweep_g = parser.add_argument_group("Sweep scope")
    sweep_g.add_argument("--layers", type=int, nargs="+", default=list(range(0, 40)))
    sweep_g.add_argument("--seed", type=int, default=42)
    sweep_g.add_argument("--probe_types", type=str, nargs="+", default=["custom"], help="Architectures given to Optuna search.")
    
    train_g = parser.add_argument_group("Training hyperparameters")
    #added lrs and batch sizes here to remove hardcoding in optuna
    train_g.add_argument("--lrs", type=float, nargs="+", default=[1e-5, 1e-4, 1e-3, 1e-2], help="Learning rate grid.")
    train_g.add_argument("--batch_sizes", type=int, nargs="+", default=[64, 128, 256, 512], help="Batch size grid.")
    train_g.add_argument("--n_trials", type=int, default=30, help="Number of Optuna trials per layer.")
    train_g.add_argument("--num_epochs", type=int, default=50)
    train_g.add_argument("--patience", type=int, default=10)
    
    par_g = parser.add_argument_group("Parallelisation")
    par_g.add_argument("--n_workers", type=int, default=4, help="Number of Optuna trials to run simultaneously per layer.")
    par_g.add_argument("--device", type=str, default="cuda")
    par_g.add_argument("--preload_to_gpu", action="store_true", default=False)
    par_g.add_argument("--no_compile", action="store_true", default=False, help="Disable torch.compile (useful for debugging).")
    
    misc_g = parser.add_argument_group("Misc")
    misc_g.add_argument("--dry_run", action="store_true", default=False)
    misc_g.add_argument("--results_json", type=str, default="")
    misc_g.add_argument("--no_wandb", action="store_true", default=False)
    misc_g.add_argument("--no_tensorboard", action="store_true", default=False)
    
    return parser

def args_to_config(args: argparse.Namespace) -> ProbeConfig:
    return ProbeConfig(
        base_dir=args.base_dir,
        model_name=args.model_name,
        train_datasets=args.train_datasets,
        val_datasets=args.val_datasets,
        output_dir=args.output_dir,
        use_svd=args.use_svd,
        svd_dim=args.svd_dim,
        layers=sorted(set(args.layers)),
        seed=args.seed,
        probe_types=args.probe_types,
        lrs=args.lrs,
        batch_sizes=args.batch_sizes,
        n_trials=args.n_trials,
        num_epochs=args.num_epochs,
        patience=args.patience,
        n_workers=args.n_workers,
        device=args.device,
        preload_to_gpu=args.preload_to_gpu,
        use_compile=not args.no_compile,
        use_wandb=not args.no_wandb,
        use_tensorboard=not args.no_tensorboard,
    )

def main() -> None:
    parser = build_parser()
    args   = parser.parse_args()
    cfg    = args_to_config(args)

    print("\n" + "=" * 60)
    print("PROBE SWEEP CONFIG")
    print("=" * 60)
    print(f"  model_name      : {cfg.model_name}")
    print(f"  train_datasets  : {cfg.train_datasets}")
    print(f"  SVD Projection  : {cfg.use_svd} (dim={cfg.svd_dim})")
    print(f"  layers          : len={len(cfg.layers)}")
    print(f"  probe_types     : {cfg.probe_types}")
    print(f"  total layers    : {len(cfg.layers)}")
    print("=" * 60 + "\n")

    if args.dry_run:
        print("[run_sweep] --dry_run set. Exiting without training.")
        return

    cache = preload_all_activations(cfg)
    if not cache:
        print("[run_sweep] ERROR: No activation files found. Check your paths.")
        sys.exit(1)

    results = run_sweep(cfg, cache)

    results_json = args.results_json or os.path.join(cfg.output_dir, "probe_results.json")
    save_results_json(results, results_json)

    print("[run_sweep] Done.")

if __name__ == "__main__":
    main()
