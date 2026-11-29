#!/usr/bin/env python3
"""
Train linear probes on saved activations: logistic regression, difference of means,
and linear discriminant analysis (LDA).

Uses the same directory layout and loading rules as ``train.train_probing_network``:
``activations_balanced/`` / ``validation/activations/`` with optional
``layer_{L}_balanced.pt`` preprojected files under ``activations_balanced/`` and
``validation_activations/``.

Run from the repo root, for example::

    python src/train_linear_probes.py \\
        --probe_output_dir current_run \\
        --train_layers 10 12 14 16 \\
        --train_activations_dir /path/to/train/activations \\
        --val_activations_dir /path/to/val/activations

Use ``--train_layers -1`` alone to auto-detect every layer that has both train and
validation activation files (same rules as data loading: preprojected
``layer_*_balanced.pt`` or raw ``layer_*_*.pt`` shards).
"""

from __future__ import annotations

import argparse
import glob
import os
import pickle
import re
import sys
from typing import Any

import numpy as np
import torch as t
import wandb
from scipy.special import expit
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report, f1_score, roc_auc_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from tqdm import tqdm
import torch

# Ensure ``src`` is on path when executed as ``python src/train_linear_probes.py``
_SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
if _SCRIPT_DIR not in sys.path:
    sys.path.insert(0, _SCRIPT_DIR)

from utils import load_activations, load_preprojected_dataset

METHOD_CHOICES = ("logreg", "dom", "lda")


class DifferenceOfMeansClassifier:
    """
    Binary linear classifier: direction w = mu_pos - mu_neg, threshold at the
    midpoint of class projections onto w.
    """

    def __init__(self):
        self.mean_neg_: np.ndarray | None = None
        self.mean_pos_: np.ndarray | None = None
        self.w_: np.ndarray | None = None
        self.threshold_: float = 0.0

    def fit(self, X: np.ndarray, y: np.ndarray) -> DifferenceOfMeansClassifier:
        y = np.asarray(y).astype(int).ravel()
        X0 = X[y == 0]
        X1 = X[y == 1]
        if X0.size == 0 or X1.size == 0:
            raise ValueError("Difference-of-means requires both classes in training data.")
        self.mean_neg_ = X0.mean(axis=0)
        self.mean_pos_ = X1.mean(axis=0)
        self.w_ = self.mean_pos_ - self.mean_neg_
        norm = np.linalg.norm(self.w_)
        if norm < 1e-12:
            self.w_ = np.zeros_like(self.w_)
            self.threshold_ = 0.0
        else:
            m0 = float(np.dot(self.mean_neg_, self.w_))
            m1 = float(np.dot(self.mean_pos_, self.w_))
            self.threshold_ = (m0 + m1) / 2.0
        return self

    def decision_function(self, X: np.ndarray) -> np.ndarray:
        assert self.w_ is not None
        return X @ self.w_ - self.threshold_

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        p1 = expit(self.decision_function(X))
        return np.column_stack([1.0 - p1, p1])

    def predict(self, X: np.ndarray) -> np.ndarray:
        return (self.decision_function(X) >= 0).astype(np.int64)

        # Wrap in a sklearn-compatible object
class TorchLogRegWrapper:
    def __init__(self, linear, mean=None, std=None, device="cpu"):
        self.linear = linear.cpu().eval()
        self.mean = mean
        self.std = std
    def _prep(self, X):
        if self.mean is not None:
            X = (X - self.mean) / self.std
        return torch.tensor(X, dtype=torch.float32)
    def decision_function(self, X):
        with torch.no_grad():
            return self.linear(self._prep(X)).squeeze().numpy()
    def predict_proba(self, X):
        scores = torch.sigmoid(self.linear(self._prep(X)).squeeze())
        with torch.no_grad():
            p1 = scores.numpy()
        return np.column_stack([1 - p1, p1])
    def predict(self, X):
        return (self.decision_function(X) >= 0).astype(np.int64)


def _layers_from_preprojected_balanced(projected_dir: str) -> set[int]:
    out: set[int] = set()
    for p in glob.glob(os.path.join(projected_dir, "layer_*_balanced.pt")):
        m = re.match(r"layer_(\d+)_balanced\.pt$", os.path.basename(p))
        if m:
            out.add(int(m.group(1)))
    return out


def _layers_from_activation_shards(activations_dir: str) -> set[int]:
    """Match ``layer_{idx}_*.pt`` (same as ``utils.load_activations``)."""
    out: set[int] = set()
    if not os.path.isdir(activations_dir):
        return out
    for p in glob.glob(os.path.join(activations_dir, "layer_*_*.pt")):
        m = re.match(r"layer_(\d+)_", os.path.basename(p))
        if m:
            out.add(int(m.group(1)))
    return out


def discover_train_layers(train_activations_dir: str, val_activations_dir: str) -> list[int]:
    """
    Layers that exist for both train and validation (intersection), sorted.
    Prefers preprojected layout when both dirs have ``layer_*_balanced.pt`` files.
    """
    has_pre = (
        os.path.isdir(train_activations_dir)
        and os.path.isdir(val_activations_dir)
        and glob.glob(os.path.join(train_activations_dir, "layer_*_balanced.pt"))
        and glob.glob(os.path.join(val_activations_dir, "layer_*_balanced.pt"))
    )
    if has_pre:
        train_l = _layers_from_preprojected_balanced(train_activations_dir)
        val_l = _layers_from_preprojected_balanced(val_activations_dir)
        layers = sorted(train_l & val_l)
        if layers:
            return layers

    train_l = _layers_from_activation_shards(train_activations_dir)
    val_l = _layers_from_activation_shards(val_activations_dir)
    return sorted(train_l & val_l)


def _load_layer_datasets(
    train_activations_dir: str,
    val_activations_dir: str,
    l_idx: int,
    device: str,
    project: bool,
):
    if (
        os.path.exists(train_activations_dir)
        and os.path.exists(val_activations_dir)
        and glob.glob(os.path.join(train_activations_dir, f"layer_{l_idx}_balanced.pt"))
        and glob.glob(os.path.join(val_activations_dir, f"layer_{l_idx}_balanced.pt"))
    ):
        dataset_train = load_preprojected_dataset(train_activations_dir, l_idx)
        dataset_val = load_preprojected_dataset(val_activations_dir, l_idx)
    else:
        dataset_train = load_activations(train_activations_dir, l_idx, device, project)
        dataset_val = load_activations(val_activations_dir, l_idx, device, project)

    return dataset_train, dataset_val


def _tensors_to_numpy(dataset):
    x, y = dataset.tensors
    x_np = x.detach().cpu().float().numpy()
    y_np = y.detach().cpu().float().numpy().ravel()
    return x_np, y_np


def _binary_metrics(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    y_score: np.ndarray,
) -> dict[str, float]:
    """Accuracy, F1, AUROC (NaN if only one class in y_true)."""
    y_true = np.asarray(y_true).astype(int).ravel()
    y_pred = np.asarray(y_pred).astype(int).ravel()
    y_score = np.asarray(y_score).astype(np.float64).ravel()
    acc = float(accuracy_score(y_true, y_pred))
    f1 = float(f1_score(y_true, y_pred, zero_division=0))
    if len(np.unique(y_true)) < 2:
        auroc = float("nan")
    else:
        try:
            auroc = float(roc_auc_score(y_true, y_score))
        except ValueError:
            auroc = float("nan")
    return {"accuracy": acc, "f1": f1, "auroc": auroc}


def _fit_probe(
    method: str,
    x_train: np.ndarray,
    y_train: np.ndarray,
    C: float,
    max_iter: int,
    standardize: bool,
) -> Any:
    y_train_int = np.asarray(y_train).astype(int).ravel()

    if method == "logreg":
        import torch
        import torch.nn as nn
    
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        
        # Standardize manually if needed
        if standardize:
            mean = x_train.mean(axis=0)
            std = x_train.std(axis=0) + 1e-8
            x_train = (x_train - mean) / std
        
        X_t = torch.tensor(x_train, dtype=torch.float32, device=device)
        y_t = torch.tensor(y_train_int, dtype=torch.float32, device=device)
        
        dim = X_t.shape[1]
        linear = nn.Linear(dim, 1).to(device)
        optimizer = torch.optim.LBFGS(linear.parameters(), max_iter=20, line_search_fn="strong_wolfe")
        loss_fn = nn.BCEWithLogitsLoss()
        
        for _ in range(max_iter // 20):  # LBFGS converges fast
            def closure():
                optimizer.zero_grad()
                loss = loss_fn(linear(X_t).squeeze(), y_t)
                # L2 regularization (C is inverse reg strength)
                loss = loss + (0.5 / C) * linear.weight.pow(2).sum()
                loss.backward()
                return loss
            optimizer.step(closure)

        return TorchLogRegWrapper(
                linear,
                mean=mean if standardize else None,
                std=std if standardize else None,
                )

    if method == "dom":
        return DifferenceOfMeansClassifier().fit(x_train, y_train_int)
    
    if method == "lda":
            lda = LinearDiscriminantAnalysis(solver="svd", store_covariance=False)
            max_samples = 20000
            if len(x_train) > max_samples:
                idx = np.random.choice(len(x_train), max_samples, replace=False)
                x_fit, y_fit = x_train[idx], y_train_int[idx]
            else:
                x_fit, y_fit = x_train, y_train_int
            return lda.fit(x_fit, y_fit)


def _val_scores(model: Any, x_val: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Return (y_pred, y_score) with y_score = P(class 1) for AUROC."""
    if hasattr(model, "predict_proba"):
        proba = model.predict_proba(x_val)
        y_score = proba[:, 1]
    else:
        y_score = model.decision_function(x_val)
    y_pred = model.predict(x_val)
    return np.asarray(y_pred).astype(int).ravel(), np.asarray(y_score).astype(np.float64).ravel()


def main():
    parser = argparse.ArgumentParser(
        description="Train linear probes (logreg, difference of means, LDA) on activations."
    )
    parser.add_argument(
        "--probe_output_dir",
        type=str,
        required=True,
        help="Run directory (same as complete_pipeline --probe_output_dir).",
    )
    parser.add_argument(
        "--probes_subdir",
        type=str,
        default="trained_probes_linear",
        help="Subfolder under --probe_output_dir where pickle probes are written (default: trained_probes_linear).",
    )
    parser.add_argument(
        "--train_activations_dir",
        type=str,
        required=True,
        help="Path to directory containing training activation files (layer_*_balanced.pt or layer_*_*.pt shards).",
    )
    parser.add_argument(
        "--val_activations_dir",
        type=str,
        required=True,
        help="Path to directory containing validation activation files (layer_*_balanced.pt or layer_*_*.pt shards).",
    )
    parser.add_argument(
        "--train_layers",
        nargs="+",
        type=int,
        required=True,
        help="Layer indices, e.g. 10 12 14 16. Use -1 alone to train all layers found on disk.",
    )
    parser.add_argument(
        "--methods",
        nargs="+",
        choices=METHOD_CHOICES,
        default=list(METHOD_CHOICES),
        help="Probe types to train (default: all).",
    )
    parser.add_argument(
        "--no_wandb",
        action="store_true",
        help="Disable Weights & Biases logging (on by default; same project as train.py).",
    )
    parser.add_argument(
        "--device",
        type=str,
        default="cuda" if t.cuda.is_available() else "cpu",
        help="Device for activation loading when using raw .pt shards (not preprojected).",
    )
    parser.add_argument(
        "--project",
        action="store_true",
        help="Project activations with saved SVD matrices (same as pipeline --project).",
    )
    parser.add_argument(
        "--model_name",
        type=str,
        default="google-gemma-2-2b-it",
        help="Used only for output filenames (safe chars).",
    )
    parser.add_argument(
        "--C",
        type=float,
        default=1.0,
        help="Inverse regularization strength for LogisticRegression.",
    )
    parser.add_argument(
        "--max_iter",
        type=int,
        default=2000,
        help="Maximum iterations for logistic regression.",
    )
    parser.add_argument(
        "--no_standardize",
        action="store_true",
        help="Do not apply StandardScaler before logreg/LDA (DoM never uses a scaler).",
    )
    args = parser.parse_args()

    if -1 in args.train_layers:
        if len(args.train_layers) != 1:
            parser.error("When using -1 for all layers, pass only -1 (no other layer indices).")
        discovered = discover_train_layers(args.train_activations_dir, args.val_activations_dir)
        if not discovered:
            parser.error(
                f"No layers found under train={args.train_activations_dir!r} / "
                f"val={args.val_activations_dir!r} "
                "(need matching train/val activations or preprojected layer_*_balanced.pt)."
            )
        args.train_layers = discovered
        print(f"Training all discovered layers: {args.train_layers}")

    model_name_safe = args.model_name.replace("/", "_")
    probes_dir = os.path.join(args.probe_output_dir, args.probes_subdir)
    os.makedirs(probes_dir, exist_ok=True)

    standardize = not args.no_standardize

    for l_idx in tqdm(args.train_layers, desc="Linear probes"):
        dataset_train, dataset_val = _load_layer_datasets(
            args.train_activations_dir, args.val_activations_dir,
            l_idx, args.device, args.project,
        )
        x_train, y_train = _tensors_to_numpy(dataset_train)
        x_val, y_val = _tensors_to_numpy(dataset_val)

        probe_dim = x_train.shape[1]

        for method in args.methods:
            model = _fit_probe(
                method,
                x_train,
                y_train,
                args.C,
                args.max_iter,
                standardize,
            )
            y_pred, y_score = _val_scores(model, x_val)
            metrics = _binary_metrics(y_val.astype(int), y_pred, y_score)

            out_name = f"{model_name_safe}_{method}_layer_{l_idx}_{probe_dim}d.pkl"
            out_path = os.path.join(probes_dir, out_name)

            if not args.no_wandb:
                config = {
                    "layer": l_idx,
                    "probe_type": method,
                    "model_name": args.model_name,
                    "probe_dim": probe_dim,
                    "C": args.C,
                    "max_iter": args.max_iter,
                    "standardize": standardize if method in ("logreg", "lda") else False,
                    "project": args.project,
                }
                run_name = f"{model_name_safe}_layer_{l_idx}_{method}_{probe_dim}d"
                run = wandb.init(
                    entity="jerrycloud3316-ai-club-iit-madras",
                    project="probe-training",
                    name=run_name,
                    group=f"{model_name_safe}_linear_probes",
                    config=config,
                )
                log_payload = {
                    "accuracy/val": metrics["accuracy"],
                    "f1/val": metrics["f1"],
                    "auroc/val": metrics["auroc"],
                }
                run.log(log_payload)
                run.finish()

            payload = {
                "model": model,
                "method": method,
                "layer": l_idx,
                "probe_dim": probe_dim,
                "model_name": args.model_name,
                "project": args.project,
                "metrics_val": metrics,
            }
            with open(out_path, "wb") as f:
                pickle.dump(payload, f, protocol=pickle.HIGHEST_PROTOCOL)

            print(
                f"\nLayer {l_idx} | method={method} | "
                f"acc={metrics['accuracy']:.4f} | "
                f"F1={metrics['f1']:.4f} | "
                f"AUROC={metrics['auroc']}"
            )
            print(f"Saved: {out_path}")
            print(classification_report(y_val, y_pred, digits=4))


if __name__ == "__main__":
    main()