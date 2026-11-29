#!/usr/bin/env python3
"""
eval_pipeline.py
================
Evaluates T/F and EOS probes against activations across different datasets and token positions.
Computes AUROC, permutation p-values, accuracy, and F1. Outputs deterministic raw CSVs.

Probe types: legacy ``lr`` (.pt weights), ``mlp``, or sklearn probes from
``train_linear_probes.py`` — ``logreg``, ``lda``, ``dom`` (pickled under
``--probe_dir``, glob ``*_{method}_layer_{L}_*.pkl``). Typical split: train/val
activations balanced; point ``--acts_dir`` at test activations and use
``--act_format per_stmt`` when the test set is unbalanced.

SVD probes: pass ``--svd_dir`` (directory of ``projection_matrix_layer_{L}.pt`` files)
and optionally ``--svd_probe_dir`` (probes trained on SVD-projected activations).
When both are provided, a second eval pass is run; results are tagged
``probe_variant='svd'`` in the output CSV (standard pass tagged ``'standard'``).
"""

import argparse
import os
import gc
import glob
import pickle
import numpy as np
import pandas as pd
from scipy.special import expit
import torch
import torch.nn as nn
from sklearn.metrics import accuracy_score, f1_score, roc_auc_score
from tqdm import tqdm
import warnings
import torch
from train_linear_probes import TorchLogRegWrapper, DifferenceOfMeansClassifier
from combine_acts import (
    process_layer_tf, process_layer_eos,
    process_layer_tf_grouped, process_layer_eos_grouped,
    _is_grouped_layer_file,
)

warnings.filterwarnings('ignore')

# ── Pickle compatibility: DOM probes are saved with __main__ as origin ─────────
# When train_linear_probes.py is run directly as a script, pickle records class
# paths under __main__, e.g. __main__.DifferenceOfMeansClassifier.
# Injecting them into sys.modules['__main__'] lets pickle.load() resolve them.
import sys as _sys
_main = _sys.modules['__main__']
if not hasattr(_main, 'DifferenceOfMeansClassifier'):
    _main.DifferenceOfMeansClassifier = DifferenceOfMeansClassifier
if not hasattr(_main, 'TorchLogRegWrapper'):
    _main.TorchLogRegWrapper = TorchLogRegWrapper



# ── MLP architecture (must match training exactly; no Sigmoid here) ────────────
class ProbingNetwork(nn.Module):
    def __init__(self, input_dim):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(input_dim, 256), nn.LeakyReLU(),
            nn.Linear(256, 64),        nn.LeakyReLU(),
            nn.Linear(64, 32),         nn.LeakyReLU(),
            nn.Linear(32, 1)
        )
    def forward(self, x):
        return self.net(x)

# ── Data loaders ──────────────────────────────────────────────────────────────
def load_acts_labels(pt_path):
    data = torch.load(pt_path, map_location='cpu', weights_only=False)
    X = np.array(data['activations'], dtype=np.float32)
    y = np.array(data['labels'],      dtype=np.int8).ravel()
    return X, y

def load_acts_labels_from_dir(acts_dir, layer_idx):
    pattern = os.path.join(acts_dir, f"layer_{layer_idx}_stmt_*.pt")
    files   = sorted(glob.glob(pattern),
                     key=lambda f: int(os.path.basename(f).split('_stmt_')[1].replace('.pt','')))
    if not files:
        raise FileNotFoundError(f"No files for layer {layer_idx} in {acts_dir}")
    acts_list, labels_list = [], []
    for f in files:
        d = torch.load(f, map_location='cpu', weights_only=False)
        acts_list.append(np.array(d['activations'], dtype=np.float32))
        labels_list.append(np.array(d['labels'],    dtype=np.int8).ravel())
    return np.concatenate(acts_list), np.concatenate(labels_list)


def resolve_acts_dir(acts_dir: str) -> str:
    """
    Find the actual directory containing activation .pt files.

    Zip archives can create arbitrarily deep nested structures, e.g.:
      acts_dir/jl_fs/gemma-2-2b-it/halueval_eos/activations/gemma-2-2b-it/eos/layer_0_stmt_0.pt

    Critically, some archives also contain sibling directories (e.g. last_gen/)
    that also hold .pt files. We use the acts_dir name to determine the expected
    position token ('eos' or 'tf') and prefer directories ending with that token.
    """
    def _has_acts(d):
        return (
            bool(glob.glob(os.path.join(d, "layer_*.pt")))
            or bool(glob.glob(os.path.join(d, "layer_*_stmt_*.pt")))
            or bool(glob.glob(os.path.join(d, "unique_only", "layer_*.pt")))
        )

    if _has_acts(acts_dir):
        return acts_dir  # already correct

    # Extract the expected position token from the acts_dir name.
    # e.g. halueval_eos → 'eos',  triviaqa_tf → 'tf'
    basename = os.path.basename(acts_dir.rstrip("/"))
    pos_token = None
    for tok in ("_eos", "_tf"):
        if basename.endswith(tok):
            pos_token = tok[1:]   # 'eos' or 'tf'
            break

    def _best_match(matches):
        """
        From a list of file paths, pick the one whose parent directory name
        matches pos_token (exact match).  Falls back to first match if none qualify.
        """
        if pos_token:
            preferred = [m for m in matches
                         if os.path.basename(os.path.dirname(m)) == pos_token]
            if preferred:
                return preferred[0]
        return matches[0]

    # Recursive sentinel search — only one stat per sentinel name
    for sentinel in ("layer_0_stmt_0.pt", "layer_0_balanced.pt", "layer_0.pt"):
        matches = glob.glob(os.path.join(acts_dir, "**", sentinel), recursive=True)
        if matches:
            best = _best_match(matches)
            resolved = os.path.dirname(best)
            depth = resolved[len(acts_dir):].count(os.sep)
            print(f"  [resolve_acts_dir] Remapped (depth={depth}, token={pos_token}): "
                  f"{acts_dir}  →  {resolved}", flush=True)
            return resolved

    # Last resort: any layer_*.pt anywhere
    matches = glob.glob(os.path.join(acts_dir, "**", "layer_*.pt"), recursive=True)
    if matches:
        best = _best_match(matches)
        resolved = os.path.dirname(best)
        print(f"  [resolve_acts_dir] Remapped (fallback, token={pos_token}): "
              f"{acts_dir}  →  {resolved}", flush=True)
        return resolved

    print(f"  [resolve_acts_dir] WARNING: no .pt files found anywhere under {acts_dir}", flush=True)
    return acts_dir



def make_loader(acts_dir, fmt,unique_only_save_dir):
    if fmt == 'balanced':
        def load(layer_idx):
            return load_acts_labels(os.path.join(acts_dir, f"layer_{layer_idx}_balanced.pt"))
    elif fmt == 'per_stmt':
        def load(layer_idx):
            return load_acts_labels_from_dir(acts_dir, layer_idx)
    elif fmt == 'unique_only':
        def load(layer_idx):
            unique_path_1 = os.path.join(acts_dir, "unique_only", f"layer_{layer_idx}_unique_only.pt")
            if unique_only_save_dir is not None:
                unique_path_2 = os.path.join(unique_only_save_dir, f"layer_{layer_idx}_unique_only.pt")
            else:
                unique_path_2 = unique_path_1

            if os.path.exists(unique_path_1):
                return load_acts_labels(unique_path_1)
            elif os.path.exists(unique_path_2):
                return load_acts_labels(unique_path_2)
            
            output_dir = os.path.join(acts_dir, "unique_only")
            if unique_only_save_dir is not None:
                output_dir = unique_only_save_dir
            os.makedirs(output_dir, exist_ok=True)
            
            target_path = unique_path_2

            # ── Strategy 1: per-statement shards (layer_L_stmt_*.pt) ──────
            has_shards = bool(glob.glob(
                os.path.join(acts_dir, f"layer_{layer_idx}_stmt_*.pt")
            ))
            if has_shards:
                print(f"  [unique_only] Building from per-stmt shards  layer={layer_idx}", flush=True)
                if "eos" in acts_dir.lower():
                    success = process_layer_eos(layer_idx, acts_dir, output_dir)
                else:
                    success = process_layer_tf(layer_idx, acts_dir, output_dir)
                if success and os.path.exists(target_path):
                    print(f"  [unique_only] Created: {target_path}", flush=True)
                    return load_acts_labels(target_path)

            # ── Strategy 2: balanced file (layer_L_balanced.pt) ──────────
            balanced_path = os.path.join(acts_dir, f"layer_{layer_idx}_balanced.pt")
            if os.path.exists(balanced_path):
                print(f"  [unique_only] No shards — copying balanced file for layer={layer_idx}", flush=True)
                data = torch.load(balanced_path, map_location="cpu", weights_only=False)
                torch.save(data, target_path)
                print(f"  [unique_only] Created: {target_path}", flush=True)
                return load_acts_labels(target_path)

            # ── Strategy 3: grouped layer file (layer_L.pt from group_by_layer.py) ──
            grouped_path = os.path.join(acts_dir, f"layer_{layer_idx}.pt")
            if os.path.exists(grouped_path):
                data = torch.load(grouped_path, map_location="cpu", weights_only=False)
                if _is_grouped_layer_file(data):
                    print(f"  [unique_only] Building from grouped layer file  layer={layer_idx}", flush=True)
                    if "eos" in acts_dir.lower():
                        success = process_layer_eos_grouped(layer_idx, acts_dir, output_dir)
                    else:
                        success = process_layer_tf_grouped(layer_idx, acts_dir, output_dir)
                    if success and os.path.exists(target_path):
                        print(f"  [unique_only] Created: {target_path}", flush=True)
                        return load_acts_labels(target_path)
                else:
                    # Not a grouped file (e.g. already a flat activations dict) — safe to copy directly
                    print(f"  [unique_only] No shards/balanced/grouped — copying {os.path.basename(grouped_path)} for layer={layer_idx}", flush=True)
                    torch.save(data, target_path)
                    print(f"  [unique_only] Created: {target_path}", flush=True)
                    return load_acts_labels(target_path)

            raise FileNotFoundError(
                f"Cannot create unique_only for layer {layer_idx}: "
                f"no per-stmt shards, balanced file, or *.pt found in {acts_dir}"
            )
    else:
        raise ValueError(f"Unknown act_format: {fmt}")
    return load


# ── SVD helpers (mirrors shap_pipeline.py) ────────────────────────────────────
def load_svd_matrix(svd_dir, layer_idx):
    """
    Load SVD projection matrix for a given layer from svd_dir.
    Tries two naming conventions (in order):
      1. projection_matrix_layer_{L}.pt   (output of perform_svd.py / svd_components_* dir)
      2. *_layer_{L}_svd_*.pt glob        (alternate naming in svd_bases dirs)
    Returns None if no file is found.
    """
    if svd_dir is None:
        return None

    # Convention 1: canonical name from perform_svd.py
    fpath = os.path.join(svd_dir, f"projection_matrix_layer_{layer_idx}.pt")
    if os.path.exists(fpath):
        mat = torch.load(fpath, map_location="cpu", weights_only=False).float()
        print(f"  [svd] loaded projection  layer={layer_idx}  shape={tuple(mat.shape)}", flush=True)
        return mat

    # Convention 2: *_layer_{L}_svd_*.pt  (e.g. gemma-2-2b-it_layer_10_svd_576.pt)
    alt_candidates = sorted(glob.glob(
        os.path.join(svd_dir, f"*_layer_{layer_idx}_svd_*.pt")
    ))
    if alt_candidates:
        fpath = alt_candidates[0]
        mat = torch.load(fpath, map_location="cpu", weights_only=False).float()
        print(f"  [svd] loaded projection (alt name)  layer={layer_idx}  "
              f"shape={tuple(mat.shape)}  file={os.path.basename(fpath)}", flush=True)
        return mat

    print(f"  [svd] WARNING: no SVD matrix found for layer {layer_idx} in {svd_dir} — skipping SVD pass", flush=True)
    return None


def apply_svd(acts: np.ndarray, proj: torch.Tensor, device: str = "cpu") -> np.ndarray:
    """Project activations: X_proj = X @ proj.T  (same convention as shap_pipeline)."""
    acts_t = torch.from_numpy(acts).float().to(device)
    out = torch.mm(acts_t, proj.to(device))
    return out.cpu().numpy()


# ── Permutation test ──────────────────────────────────────────────────────────
def permutation_test(y_true, y_scores, n_perms):
    """
    Shuffle true labels n_perms times; each time compute AUROC against
    the fixed predicted scores. Returns (p_value, null_mean, null_max).
    """
    try:
        observed = roc_auc_score(y_true, y_scores)
    except ValueError:
        return float('nan'), float('nan'), float('nan')

    null_aucs = []
    for _ in range(n_perms):
        y_shuffled = np.random.permutation(y_true)
        try:
            null_aucs.append(roc_auc_score(y_shuffled, y_scores))
        except ValueError:
            #print error
            print("ValueError in permutation test,skipping this permutation", flush=True)
            continue

    null_aucs = np.array(null_aucs)
    p_value   = (np.sum(null_aucs >= observed) + 1) / (n_perms + 1)
    return p_value, float(null_aucs.mean()), float(null_aucs.max())

# ── Metric helpers ────────────────────────────────────────────────────────────
def compute_metrics(y_true, y_pred, y_scores):
    acc   = accuracy_score(y_true, y_pred)
    f1    = f1_score(y_true, y_pred, zero_division=0)
    try:
        auroc = roc_auc_score(y_true, y_scores)
    except ValueError:
        auroc = float('nan')
    return acc, f1, auroc

class DimMismatchError(ValueError):
    """Raised when a probe checkpoint expects a different input_dim than X.shape[1]."""
    def __init__(self, expected_dim: int, got_dim: int, probe_path: str):
        super().__init__(
            f"Probe expects input_dim={expected_dim}, but got activations with dim={got_dim}. "
            f"If this is an SVD probe, ensure activations are projected first. ({probe_path})"
        )
        self.expected_dim = expected_dim
        self.got_dim = got_dim


def get_scores_mlp(probe_path, X, device="cpu"):
    """
    Load an MLP probe checkpoint and score activations X.
    Infers input_dim from the checkpoint weight so that SVD probes
    (trained on 576-dim projected acts) also work without any extra wiring.
    Raises DimMismatchError when the probe's expected input_dim ≠ X.shape[1],
    so callers can recover (e.g. by projecting X through SVD first).
    """
    state = torch.load(probe_path, map_location="cpu", weights_only=False)
    if isinstance(state, dict) and 'model_state_dict' in state:
        state = state['model_state_dict']

    # Infer input_dim from the first linear layer weight in the checkpoint
    first_weight_key = next((k for k in state if k.endswith('.weight')), None)
    if first_weight_key is not None:
        input_dim = state[first_weight_key].shape[1]
    else:
        input_dim = X.shape[1]

    # Guard: if dim doesn't match, let the caller decide (e.g. apply SVD first)
    if input_dim != X.shape[1]:
        raise DimMismatchError(input_dim, X.shape[1], probe_path)

    model = ProbingNetwork(input_dim).to(device)
    model.load_state_dict(state)
    model.eval()
    X_t = torch.tensor(X, dtype=torch.float32).to(device)
    with torch.no_grad():
        logits = model(X_t).squeeze()
        scores = torch.sigmoid(logits).cpu().numpy()
    del X_t
    if device != "cpu":
        torch.cuda.empty_cache()
    gc.collect()
    return scores


def get_scores_lr(probe_path, X):
    ckpt   = torch.load(probe_path, map_location='cpu', weights_only=False)
    # The linear layer ckpt may contain raw tensor 'weights'
    W      = ckpt['weights'].numpy()
    b      = ckpt['bias'].numpy()
    logits = X @ W.T + b
    return (1 / (1 + np.exp(-logits))).ravel()

# Sklearn / pickle probes from train_linear_probes.py (logreg, lda, dom)
LINEAR_PICKLE_METHODS = frozenset({"logreg", "lda", "dom"})

def get_scores_linear_pickle(probe_path, X):
    """
    Load a probe saved by train_linear_probes.py (pickle with key 'model').
    Returns P(class=1) when predict_proba exists, else sigmoid of decision_function
    for consistency with AUROC on [0,1]-ish scores.
    """
    with open(probe_path, "rb") as f:
        payload = pickle.load(f)
    model = payload["model"]
    X = np.asarray(X, dtype=np.float64)
    if hasattr(model, "predict_proba"):
        proba = model.predict_proba(X)
        return np.asarray(proba[:, 1], dtype=np.float64).ravel()
    df = model.decision_function(X)
    return expit(np.asarray(df, dtype=np.float64).ravel())

# ── Main ──────────────────────────────────────────────────────────────────────
def main():
    parser = argparse.ArgumentParser(description="Evaluate probes on activations, run permute-test.")
    parser.add_argument("--model", type=str, required=True, help="Model name (e.g., gemma-2-2b-it)")
    parser.add_argument("--dataset", type=str, required=True, help="Dataset name (e.g., triviaqa)")
    parser.add_argument("--probe_dir", type=str, required=True, help="Directory containing the probes")
    parser.add_argument(
        "--probe_type",
        type=str,
        choices=["lr", "mlp", "logreg", "lda", "dom"],
        required=True,
        help="lr/mlp: legacy .pt probes. logreg/lda/dom: pickles from train_linear_probes.py "
        "(glob *_{method}_layer_{L}_*.pkl under --probe_dir).",
    )
    parser.add_argument("--probe_prefix", type=str, default="probe", help="Prefix for MLP probes (e.g. 'probe', '')")
    parser.add_argument("--probe_train", type=str, required=True, help="Metadata: where was probe trained? (e.g. 'tf', 'eos')")
    parser.add_argument("--acts_dir", type=str, required=True, help="Test activations directory")
    parser.add_argument(
        "--act_format",
        type=str,
        choices=["per_stmt", "balanced", "unique_only"],
        default="per_stmt",
        help="Use per_stmt (or similar) for unbalanced test acts; balanced matches train_linear_probes val layout.",
    )
    parser.add_argument("--test_pos", type=str, required=True, help="Metadata: what test acts are these? ('tf', 'eos', 'last_q')")
    parser.add_argument("--output_csv", type=str, required=True, help="Output destination for eval metrics")
    parser.add_argument("--layers", type=int, nargs="+", default=list(range(26)))
    parser.add_argument("--n_perms", type=int, default=1000, help="Permutation test random samples")
    parser.add_argument(
        "--device",
        type=str,
        default=None,
        help="Torch device for MLP inference (e.g. 'cuda', 'cuda:0', 'cpu'). "
             "Defaults to 'cuda' if available, else 'cpu'.",
    )
    # ── SVD probe arguments ────────────────────────────────────────────────────
    parser.add_argument(
        "--svd_dir",
        type=str,
        default=None,
        help="Directory of SVD projection matrices (projection_matrix_layer_{L}.pt). "
             "Required to enable SVD probe evaluation.",
    )
    parser.add_argument(
        "--svd_probe_dir",
        type=str,
        default=None,
        help="Directory of probes trained on SVD-projected activations. "
             "Defaults to --probe_dir when --svd_dir is given.",
    )
    parser.add_argument(
        "--svd_probe_prefix",
        type=str,
        default=None,
        help="Probe filename prefix for SVD probes. Defaults to --probe_prefix.",
    )
    parser.add_argument("--unique_only_save_dir",type=str,default=None,help="Directory to save unique only activations")
    args = parser.parse_args()

    # Resolve device
    if args.device is not None:
        device = args.device
    else:
        device = "cuda" if torch.cuda.is_available() else "cpu"

    # ── Startup banner ────────────────────────────────────────────────────────
    col = 18
    print("\n" + "=" * 62, flush=True)
    print("  eval_pipeline.py", flush=True)
    print("=" * 62, flush=True)
    print(f"  {'model':<{col}}: {args.model}", flush=True)
    print(f"  {'dataset':<{col}}: {args.dataset}", flush=True)
    print(f"  {'probe_type':<{col}}: {args.probe_type}", flush=True)
    print(f"  {'probe_train':<{col}}: {args.probe_train}", flush=True)
    print(f"  {'test_pos':<{col}}: {args.test_pos}", flush=True)
    print(f"  {'act_format':<{col}}: {args.act_format}", flush=True)
    print(f"  {'probe_dir':<{col}}: {args.probe_dir}", flush=True)
    print(f"  {'acts_dir':<{col}}: {args.acts_dir}", flush=True)
    print(f"  {'unique_only_save_dir':<{col}}: {args.unique_only_save_dir}", flush=True)
    print(f"  {'output_csv':<{col}}: {args.output_csv}", flush=True)
    print(f"  {'layers':<{col}}: {args.layers}", flush=True)
    print(f"  {'n_perms':<{col}}: {args.n_perms}", flush=True)
    print(f"  {'device':<{col}}: {device}  "
          f"{'(CUDA available ✓)' if torch.cuda.is_available() else '(no CUDA)'}", flush=True)
    if args.svd_dir:
        print(f"  {'svd_dir':<{col}}: {args.svd_dir}", flush=True)
        print(f"  {'svd_probe_dir':<{col}}: {args.svd_probe_dir or '(=probe_dir)'}", flush=True)
    print("=" * 62 + "\n", flush=True)

    # Pre-checks
    if not os.path.exists(args.acts_dir):
        print(f"Activations directory not found: {args.acts_dir}. Exiting.", flush=True)
        return
    if not os.path.exists(args.probe_dir):
        print(f"Probe directory not found: {args.probe_dir}. Exiting.", flush=True)
        return

    # Transparently resolve nested unzip layout (zip extracted into a sub-folder)
    acts_dir = resolve_acts_dir(args.acts_dir)

    loader = make_loader(acts_dir=acts_dir, fmt=args.act_format, unique_only_save_dir=args.unique_only_save_dir)

    # Resolve SVD probe settings
    run_svd = args.svd_dir is not None
    svd_probe_dir    = args.svd_probe_dir    or args.probe_dir
    svd_probe_prefix = args.svd_probe_prefix or args.probe_prefix
    if run_svd:
        if not os.path.exists(args.svd_dir):
            print(f"SVD dir not found: {args.svd_dir}. SVD pass will be skipped.", flush=True)
            run_svd = False
        if not os.path.exists(svd_probe_dir):
            print(f"SVD probe dir not found: {svd_probe_dir}. SVD pass will be skipped.", flush=True)
            run_svd = False

    rows = []

    for layer in tqdm(args.layers, desc=f"Eval [{args.model}] {args.probe_type} | {args.dataset}"):
        
        # ── Build Probe File Path ──────────────────────────────────────────────
        if args.probe_type in LINEAR_PICKLE_METHODS:
            pattern = os.path.join(
                args.probe_dir, f"*_{args.probe_type}_layer_{layer}_*.pkl"
            )
            candidates = sorted(glob.glob(pattern))
            if not candidates:
                print(f"  [SKIP L{layer}] no pickle match for {pattern}", flush=True)
                continue
            if len(candidates) > 1:
                print(
                    f"  [WARN L{layer}] multiple probes; using {candidates[0]} "
                    f"({len(candidates)} matches)", flush=True
                )
            probe_path = candidates[0]
        elif args.probe_type == "lr":
            probe_path = os.path.join(args.probe_dir, f"lr_layer_{layer}.pt")
            if not os.path.exists(probe_path):
                probe_path = os.path.join(args.probe_dir, f"probe_layer_{layer}.pt")
        elif args.probe_type == "mlp":
            # Search for parallel sweep format: {model}_{type}_layer_{layer}_seed_{seed}.pt
            # Also support the legacy custom_layer_{layer}_seed_*.pt format
            patterns = [
                os.path.join(args.probe_dir, f"*_custom_layer_{layer}_seed_*.pt"),
                os.path.join(args.probe_dir, f"*_mlp_layer_{layer}_seed_*.pt"),
                os.path.join(args.probe_dir, f"custom_layer_{layer}_seed_*.pt")
            ]
            if args.probe_prefix:
                patterns.insert(0, os.path.join(args.probe_dir, f"{args.probe_prefix}_custom_layer_{layer}_seed_*.pt"))
            
            candidates = []
            for p in patterns:
                candidates.extend(glob.glob(p))
            
            candidates = sorted(list(set(candidates)))
            if not candidates:
                print(f"  [SKIP L{layer}] no mlp probe match for {patterns}")
                continue
            if len(candidates) > 1:
                print(f"  [WARN L{layer}] multiple mlp probes; using {candidates[0]} ({len(candidates)} matches)")
            probe_path = candidates[0]
        else:
            if args.probe_prefix:
                probe_path = os.path.join(args.probe_dir, f"{args.probe_prefix}_layer_{layer}.pt")
            else:
                probe_path = os.path.join(args.probe_dir, f"layer_{layer}.pt")

        if not os.path.exists(probe_path):
            print(f"  [SKIP L{layer}] probe not found: {probe_path}")
            continue

        # Extract seed name from probe filename (e.g. "..._seed_42.pt" → "42")
        import re as _re
        _seed_match = _re.search(r'seed_([^_.]+)', os.path.basename(probe_path))
        probe_seed_name = _seed_match.group(1) if _seed_match else os.path.basename(probe_path)

        try:
            X, y = loader(layer)
        except Exception as e:
            print(f"  [SKIP L{layer}] acts load failed: {e}", flush=True)
            continue

        # ── Standard probe pass ────────────────────────────────────────────
        probe_variant_label = 'standard'
        X_for_inference = X
        try:
            if args.probe_type == "lr":
                scores = get_scores_lr(probe_path, X_for_inference)
            elif args.probe_type in LINEAR_PICKLE_METHODS:
                scores = get_scores_linear_pickle(probe_path, X_for_inference)
            else:
                scores = get_scores_mlp(probe_path, X_for_inference, device=device)
        except DimMismatchError as dim_err:
            # Probe expects a different dim (e.g. SVD probe in probe_dir).
            # If SVD dir is available, project X and retry — tag row as 'svd'.
            if run_svd and args.svd_dir:
                svd_proj_std = load_svd_matrix(args.svd_dir, layer)
                if svd_proj_std is not None:
                    X_for_inference = apply_svd(X, svd_proj_std, device=device)
                    print(f"  [auto-SVD L{layer}] dim mismatch "
                          f"(acts={dim_err.got_dim} → probe={dim_err.expected_dim}), "
                          f"projecting via SVD and retrying", flush=True)
                    try:
                        scores = get_scores_mlp(probe_path, X_for_inference, device=device)
                        probe_variant_label = 'svd'
                    except Exception as e2:
                        print(f"  [SKIP L{layer}] Inference failed after auto-SVD projection: {e2}")
                        continue
                else:
                    print(f"  [SKIP L{layer}] dim mismatch and no SVD matrix for layer {layer}")
                    continue
            else:
                print(f"  [SKIP L{layer}] Probe expects dim={dim_err.expected_dim} "
                      f"but acts have dim={dim_err.got_dim}. "
                      f"Pass --svd_dir to enable auto-projection.", flush=True)
                continue
        except Exception as e:
            print(f"  [SKIP L{layer}] Inference failed: {e}")
            continue

        preds             = (scores >= 0.5).astype(int)
        acc, f1, auroc    = compute_metrics(y, preds, scores)
        p_val, n_mean, n_max = permutation_test(y, scores, args.n_perms)

        rows.append({
            'model': args.model,
            'dataset': args.dataset,
            'probe_train': args.probe_train,
            'probe_type': args.probe_type,
            'test_pos': args.test_pos,
            'probe_variant': probe_variant_label,
            'seed_name': probe_seed_name,
            'layer': layer,
            'acc': acc,
            'f1': f1,
            'auroc': auroc,
            'p_value': p_val,
            'null_mean_auroc': n_mean,
            'null_max_auroc': n_max,
        })

        # ── SVD probe pass ─────────────────────────────────────────────────
        if not run_svd:
            continue

        svd_proj = load_svd_matrix(args.svd_dir, layer)
        if svd_proj is None:
            continue

        X_svd = apply_svd(X, svd_proj, device=device)
        print(f"  [svd] projected acts {X.shape} -> {X_svd.shape}")

        # Build SVD probe path (same naming conventions as standard probes,
        # but resolved under svd_probe_dir / svd_probe_prefix)
        if args.probe_type in LINEAR_PICKLE_METHODS:
            svd_pattern = os.path.join(
                svd_probe_dir, f"*_{args.probe_type}_layer_{layer}_*.pkl"
            )
            svd_candidates = sorted(glob.glob(svd_pattern))
            if not svd_candidates:
                print(f"  [SKIP SVD L{layer}] no pickle match for {svd_pattern}")
                continue
            if len(svd_candidates) > 1:
                print(f"  [WARN SVD L{layer}] multiple probes; using {svd_candidates[0]}")
            svd_probe_path = svd_candidates[0]
        elif args.probe_type == "lr":
            svd_probe_path = os.path.join(svd_probe_dir, f"lr_layer_{layer}.pt")
            if not os.path.exists(svd_probe_path):
                svd_probe_path = os.path.join(svd_probe_dir, f"probe_layer_{layer}.pt")
        elif args.probe_type == "mlp":
            svd_patterns = [
                os.path.join(svd_probe_dir, f"*_custom_layer_{layer}_seed_*.pt"),
                os.path.join(svd_probe_dir, f"*_mlp_layer_{layer}_seed_*.pt"),
                os.path.join(svd_probe_dir, f"custom_layer_{layer}_seed_*.pt"),
            ]
            if svd_probe_prefix:
                svd_patterns.insert(
                    0,
                    os.path.join(svd_probe_dir, f"{svd_probe_prefix}_custom_layer_{layer}_seed_*.pt"),
                )
            svd_candidates = []
            for p in svd_patterns:
                svd_candidates.extend(glob.glob(p))
            svd_candidates = sorted(set(svd_candidates))
            if not svd_candidates:
                print(f"  [SKIP SVD L{layer}] no mlp probe match for {svd_patterns}")
                continue
            if len(svd_candidates) > 1:
                print(f"  [WARN SVD L{layer}] multiple mlp probes; using {svd_candidates[0]}")
            svd_probe_path = svd_candidates[0]
        else:
            if svd_probe_prefix:
                svd_probe_path = os.path.join(svd_probe_dir, f"{svd_probe_prefix}_layer_{layer}.pt")
            else:
                svd_probe_path = os.path.join(svd_probe_dir, f"layer_{layer}.pt")

        if not os.path.exists(svd_probe_path):
            print(f"  [SKIP SVD L{layer}] probe not found: {svd_probe_path}")
            continue

        try:
            if args.probe_type == "lr":
                svd_scores = get_scores_lr(svd_probe_path, X_svd)
            elif args.probe_type in LINEAR_PICKLE_METHODS:
                svd_scores = get_scores_linear_pickle(svd_probe_path, X_svd)
            else:
                svd_scores = get_scores_mlp(svd_probe_path, X_svd, device=device)
        except Exception as e:
            print(f"  [SKIP SVD L{layer}] inference failed: {e}")
            continue

        svd_preds               = (svd_scores >= 0.5).astype(int)
        svd_acc, svd_f1, svd_auroc = compute_metrics(y, svd_preds, svd_scores)
        svd_p_val, svd_n_mean, svd_n_max = permutation_test(y, svd_scores, args.n_perms)

        _svd_seed_match = _re.search(r'seed_([^_.]+)', os.path.basename(svd_probe_path))
        svd_probe_seed_name = _svd_seed_match.group(1) if _svd_seed_match else os.path.basename(svd_probe_path)

        rows.append({
            'model': args.model,
            'dataset': args.dataset,
            'probe_train': args.probe_train,
            'probe_type': args.probe_type,
            'test_pos': args.test_pos,
            'probe_variant': 'svd',
            'seed_name': svd_probe_seed_name,
            'layer': layer,
            'acc': svd_acc,
            'f1': svd_f1,
            'auroc': svd_auroc,
            'p_value': svd_p_val,
            'null_mean_auroc': svd_n_mean,
            'null_max_auroc': svd_n_max,
        })

    os.makedirs(os.path.dirname(os.path.abspath(args.output_csv)), exist_ok=True)
    df = pd.DataFrame(rows)
    df.to_csv(args.output_csv, index=False)

    if not rows:
        # ── diagnostic: help the user figure out why every layer was skipped ──
        print()
        print("=" * 62)
        print("  WARNING: 0 rows written — all layers were skipped!")
        print("  Likely causes:")
        print("   1. Wrong --act_format for the files in acts_dir")
        print("   2. No probe files matched the expected naming pattern")
        print("   3. Dimension mismatch between probe and activations")
        print()
        print(f"  acts_dir: {args.acts_dir}")
        _pt = sorted(glob.glob(os.path.join(args.acts_dir, "**", "*.pt"), recursive=True))
        if _pt:
            print(f"  .pt files found ({len(_pt)} total, first 10):")
            for _f in _pt[:10]:
                print(f"    {os.path.relpath(_f, args.acts_dir)}")
        else:
            print("  NO .pt files found in acts_dir — activations may not be unzipped yet!")
        print()
        print(f"  probe_dir: {args.probe_dir}")
        _pp = sorted(glob.glob(os.path.join(args.probe_dir, "**", "*.pt"), recursive=True) +
                     glob.glob(os.path.join(args.probe_dir, "**", "*.pkl"), recursive=True))
        if _pp:
            print(f"  probe files found ({len(_pp)} total, first 5):")
            for _f in _pp[:5]:
                print(f"    {os.path.relpath(_f, args.probe_dir)}")
        else:
            print("  NO probe files found in probe_dir!")
        print("=" * 62)
    else:
        print(f"Saved {len(rows)} evaluations to {args.output_csv}")

if __name__ == "__main__":
    main()
