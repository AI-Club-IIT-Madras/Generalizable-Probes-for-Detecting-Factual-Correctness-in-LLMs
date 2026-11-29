"""
config.py — Probe sweep configuration
======================================
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import List


@dataclass
class ProbeConfig:
    """Complete configuration for a probe hyperparameter sweep.

    Fields are grouped by concern.
    """

    # ------------------------------------------------------------------ paths

    base_dir: str = "jl_fs"
    """Root directory that contains dataset sub-dirs."""

    model_name: str = "gemma-2-2b-it"
    """Name of the source transformer model, mapped to directory names."""

    train_datasets: List[str] = field(default_factory=lambda: ["true_false"])
    val_datasets: List[str] = field(default_factory=lambda: ["val_true_false"])
    #no eval
    # eval_datasets: List[str] = field(default_factory=lambda: ["popqa_eos", "test_eos", "test_tf", "halueval_eos"])

    activation_filename_template: str = "layer_{layer}_*.pt"
    
    output_dir: str = "."
    probes_subdir: str = "trained_probes"
    logdir: str = "./runs"

    # ------------------------------------------------------------------ svd feature
    use_svd: bool = False
    """Whether to use precomputed SVD basis components to project activations."""
    
    svd_dim: int = 576
    """The number of top singular vectors to retain for SVD projection."""

    # ------------------------------------------------------------------ scope

    layers: List[int] = field(default_factory=lambda: list(range(0, 40)))
    probe_types: List[str] = field(default_factory=lambda: ["custom"])

    seed: int = 42
    """Fixed random seed for all Optuna trials."""

    # --------------------------------------------------------------- training sweeps
    # Note: Lrs and batch sizes might be purely swept by Optuna if we hook it up!
    # But allowing explicit overrides is useful.
    n_trials: int = 50
    """Number of Optuna trials to run per layer."""
    
    lrs: List[float] = field(default_factory=lambda: [1e-5, 1e-4, 1e-3, 1e-2])
    batch_sizes: List[int] = field(default_factory=lambda: [64, 128, 256, 512])
    
    num_epochs: int = 50
    patience: int = 5
    min_delta: float = 1e-4
    warmup_fraction: float = 0.1

    # --------------------------------------------------------- parallelisation

    n_workers: int = 4
    device: str = "cuda"
    preload_to_gpu: bool = False
    use_compile: bool = True
    """Use torch.compile for model optimization (disable for debugging)."""


    # ---------------------------------------------------------------- logging

    wandb_project: str = "probe-training"
    wandb_entity: str = "jerrycloud3316-ai-club-iit-madras"
    use_wandb: bool = True
    use_tensorboard: bool = True

    # ---------------------------------------------------------------- helpers
# i changed job_counts from len(self.layers) * self.n_trials*len(self.seeds) to what it is rn, correct only no?
    def job_count(self) -> int:
        return len(self.layers) * self.n_trials

    def model_name_safe(self) -> str:
        return self.model_name.replace("/", "_")

    def checkpoint_name(self, probe_type: str, layer: int, probe_dim: int) -> str:
        return f"{self.model_name_safe()}_{probe_type}_layer_{layer}_{probe_dim}d.pt"

    def run_name(self, probe_type: str, layer: int, probe_dim: int) -> str:
        return f"{self.model_name_safe()}_{probe_type}_L{layer}_{probe_dim}d"
