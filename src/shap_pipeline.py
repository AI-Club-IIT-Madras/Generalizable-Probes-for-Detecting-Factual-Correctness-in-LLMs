#!/usr/bin/env python3
"""
shap_pipeline.py
================
Compute and save raw SHAP values for non-linear (MLP) truth probes.

Run like train.py / other pipeline scripts:

    python shap_pipeline.py \\
        --probe_dirs  run_a/trained_probes  run_b/trained_probes \\
        --train_acts_dir  run/activations_balanced \\
        --test_tf_acts_dir   run/test/activations_balanced \\
        --test_eos_acts_dir  run/test/eos_activations_balanced \\
        --svd_dir     run/svd_components_576 \\
        --layers 10 12 14 16 18 20 22 24 \\
        --analyses scaling four_class \\
        --output_dir  shap_raw \\
        --background_size 256 \\
        --sample_sizes 10 100 500 1000 5000 \\
        --model_name google-gemma-2-2b-it \\
        --device cuda

Output layout
─────────────
shap_raw/
  metadata.json
  layer_<L>/
    probe_<P>/
      probe_info.json
      scaling/
        N_<N>_shap.npy      float32  [N, D]
        N_<N>_labels.npy    int8     [N]
        N_<N>_indices.npy   int32    [N]
      four_class/
        <cls>_shap.npy      float32  [N_cls, D]
        <cls>_acts.npy      float32  [N_cls, D]
        <cls>_labels.npy    int8     [N_cls]
        <cls>_indices.npy   int32    [N_cls]
      eos_scaling/
        N_<N>_shap.npy …

Row layout of T/F acts:
  row 2k   → "…answer… True"  token,  label = ground_truth
  row 2k+1 → "…answer… False" token,  label = 1 - ground_truth

Four classes (from row parity x label):
  ct  correct-true  : even row, label=1
  wf  wrong-false   : odd  row, label=1
  wt  wrong-true    : even row, label=0
  cf  correct-false : odd  row, label=0
"""

from __future__ import annotations

import argparse
import glob
import json
import os
import re
import sys
import warnings
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
import shap
from tqdm import tqdm

warnings.filterwarnings("ignore", category=UserWarning)

# ── make src and parallel_probes importable ──────────────────────────────────
_SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
_REPO_ROOT = os.path.dirname(_SCRIPT_DIR)
_PARALLEL_PROBES_DIR = os.path.join(_REPO_ROOT, "parallel probes")

for d in [_SCRIPT_DIR, _PARALLEL_PROBES_DIR]:
    if d not in sys.path:
        sys.path.insert(0, d)

from model import build_probe                                  # noqa: E402
from combine_acts import process_layer_tf, process_layer_eos   # noqa: E402

# ════════════════════════════════════════════════════════════════════════════
# SECTION 1 — ACTIVATION LOADING & TRANSFORMS
# ════════════════════════════════════════════════════════════════════════════

def _load_pt(path: str) -> Tuple[np.ndarray, np.ndarray]:
    data   = torch.load(path, map_location="cpu", weights_only=False)
    acts   = data["activations"]
    labels = data["labels"]

    if isinstance(acts, (list, tuple)):
        acts = torch.stack([a.float() if isinstance(a, torch.Tensor)
                            else torch.tensor(a, dtype=torch.float32)
                            for a in acts])
    if not isinstance(acts, torch.Tensor):
        acts = torch.tensor(acts)
    acts = acts.float()
    if acts.ndim == 1:
        acts = acts.unsqueeze(0)
    print(f"      [_load_pt] {os.path.basename(path)}  acts={tuple(acts.shape)}  dtype={acts.dtype}")

    if isinstance(labels, (list, tuple)):
        labels = torch.stack([l.float() if isinstance(l, torch.Tensor)
                              else torch.tensor(float(l))
                              for l in labels])
    if not isinstance(labels, torch.Tensor):
        labels = torch.tensor(labels)
    labels = labels.float().ravel()

    return acts.numpy(), labels.numpy().astype(np.float32)


def _create_unique_only(acts_path: str, layer_idx: int, act_type: str) -> Optional[str]:
    """
    Auto-create unique_only file for layer_idx using combine_acts functions.
    act_type: 'true_false' or 'eos'
    Returns path to the created file, or None if creation failed.
    """
    output_dir  = os.path.join(acts_path, "unique_only")
    os.makedirs(output_dir, exist_ok=True)
    unique_path = os.path.join(output_dir, f"layer_{layer_idx}_unique_only.pt")

    print(f"    [unique_only] Auto-creating for layer {layer_idx} (type={act_type}) ...")
    if act_type == "eos":
        success = process_layer_eos(layer_idx, acts_path, output_dir)
    else:
        success = process_layer_tf(layer_idx, acts_path, output_dir)

    if not success or not os.path.exists(unique_path):
        print(f"    [unique_only] WARNING: Creation failed for layer {layer_idx}")
        return None

    print(f"    [unique_only] Created: {unique_path}")
    return unique_path


def load_acts(acts_path: str,
              layer_idx: int,
              unique_only: bool = False,
              act_type: str = "true_false") -> Tuple[np.ndarray, np.ndarray]:
    """
    Load activations for one layer.

    Accepts four layouts (checked in order):
      1. A single .pt file passed directly as acts_path
      2. unique_only/layer_{L}_unique_only.pt  (if unique_only=True)
         - If file missing, auto-creates it via combine_acts functions
         - Falls back to balanced/shards only if creation also fails
      3. layer_{L}_balanced.pt
      4. layer_{L}_stmt_*.pt shards

    act_type: 'true_false' or 'eos' — used when auto-creating unique_only.
    """
    # ── Case 1: single .pt file ──────────────────────────────────────────
    if acts_path.endswith(".pt") and os.path.isfile(acts_path):
        a, l = _load_pt(acts_path)
        print(f"    [load_acts] single-file  shape={a.shape}  "
              f"label0={(l==0).sum():.0f}  label1={(l==1).sum():.0f}")
        return a, l

    # ── Case 2: unique_only ──────────────────────────────────────────────
    if unique_only:
        unique_path = os.path.join(acts_path, "unique_only", f"layer_{layer_idx}_unique_only.pt")
        if not os.path.exists(unique_path):
            print(f"    [load_acts] unique_only not found at {unique_path} — creating ...")
            unique_path = _create_unique_only(acts_path, layer_idx, act_type)

        if unique_path and os.path.exists(unique_path):
            a, l = _load_pt(unique_path)
            print(f"    [load_acts] unique_only  layer={layer_idx}  shape={a.shape}  "
                  f"label0={(l==0).sum():.0f}  label1={(l==1).sum():.0f}")
            return a, l
        else:
            print(f"    [load_acts] WARNING: Could not create unique_only for layer {layer_idx}. "
                  f"Falling back to balanced/shards.")

    # ── Case 3: balanced file ────────────────────────────────────────────
    bal_path = os.path.join(acts_path, f"layer_{layer_idx}_balanced.pt")
    if os.path.exists(bal_path):
        a, l = _load_pt(bal_path)
        print(f"    [load_acts] balanced  layer={layer_idx}  shape={a.shape}  "
              f"label0={(l==0).sum():.0f}  label1={(l==1).sum():.0f}")
        return a, l

    # ── Case 4: per-statement shards ─────────────────────────────────────
    shard_paths = sorted(glob.glob(
        os.path.join(acts_path, f"layer_{layer_idx}_stmt_*.pt")))
    if not shard_paths:
        raise FileNotFoundError(
            f"No activation files for layer {layer_idx} in {acts_path}\n"
            f"  Tried: {bal_path}\n"
            f"         {os.path.join(acts_path, f'layer_{layer_idx}_stmt_*.pt')}")

    act_list, lbl_list = [], []
    for p in tqdm(shard_paths, desc=f"    shards L{layer_idx}", leave=False):
        a, l = _load_pt(p)
        act_list.append(a); lbl_list.append(l)
    acts   = np.concatenate(act_list, axis=0)
    labels = np.concatenate(lbl_list, axis=0)
    print(f"    [load_acts] shards({len(shard_paths)})  layer={layer_idx}  "
          f"shape={acts.shape}  label0={(labels==0).sum():.0f}  label1={(labels==1).sum():.0f}")
    return acts, labels


def load_svd_matrix(svd_dir: str, layer_idx: int,
                    device: str) -> Optional[torch.Tensor]:
    if svd_dir is None:
        return None
    fpath = os.path.join(svd_dir, f"projection_matrix_layer_{layer_idx}.pt")
    if not os.path.exists(fpath):
        print(f"    [svd] WARNING: no SVD matrix found at {fpath} — skipping projection")
        return None
    mat = torch.load(fpath, map_location="cpu", weights_only=False).float()
    print(f"    [svd] loaded projection  layer={layer_idx}  shape={tuple(mat.shape)}")
    return mat.to(device)


def apply_svd(acts: np.ndarray, proj: torch.Tensor) -> np.ndarray:
    acts_t = torch.from_numpy(acts).float().to(proj.device)
    out = torch.mm(acts_t, proj.T)
    return out.cpu().numpy()


# ════════════════════════════════════════════════════════════════════════════
# SECTION 2 — FOUR-CLASS SPLITTING (T/F acts only)
# ════════════════════════════════════════════════════════════════════════════

CLASS_NAMES = ["ct", "wf", "wt", "cf"]

def split_four_classes(acts:   np.ndarray,
                       labels: np.ndarray
                       ) -> Dict[str, Tuple[np.ndarray, np.ndarray, np.ndarray]]:
    n = len(acts)
    row_parity = np.arange(n) % 2
    label_bin  = (labels >= 0.5).astype(int)

    masks = {
        "ct": (row_parity == 0) & (label_bin == 1),
        "wf": (row_parity == 1) & (label_bin == 1),
        "wt": (row_parity == 0) & (label_bin == 0),
        "cf": (row_parity == 1) & (label_bin == 0),
    }

    result = {}
    for cls, mask in masks.items():
        idx = np.where(mask)[0]
        result[cls] = (acts[idx], labels[idx], idx)

    print("    [four_class split]  " +
          "  ".join(f"{k}:{len(v[0])}" for k, v in result.items()))
    return result


# ════════════════════════════════════════════════════════════════════════════
# SECTION 3 — PROBE LOADING
# ════════════════════════════════════════════════════════════════════════════

def _probe_input_dim_from_state_dict(sd: dict) -> int:
    first_w = next(v for k, v in sd.items() if "weight" in k)
    return int(first_w.shape[1])


def load_probe(ckpt_path: str, device: str) -> Tuple[nn.Module, int]:
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)

    if isinstance(ckpt, dict) and "model_state_dict" in ckpt:
        sd = ckpt["model_state_dict"]
        print(f"      [load_probe] format=wrapped")
    elif isinstance(ckpt, dict):
        sd = ckpt
        print(f"      [load_probe] format=raw_state_dict")
    else:
        raise ValueError(f"Unrecognised checkpoint format in {ckpt_path}: {type(ckpt)}")

    probe_dim = None
    m = re.search(r"_(\d+)d\.pt$", os.path.basename(ckpt_path))
    if m:
        probe_dim = int(m.group(1))
    if probe_dim is None:
        probe_dim = _probe_input_dim_from_state_dict(sd)
    print(f"      [load_probe] probe_dim={probe_dim}  ckpt={os.path.basename(ckpt_path)}")

    model = build_probe("custom", probe_dim)
    model.load_state_dict(sd)
    model.eval().to(device)
    return model, probe_dim


def discover_probes(probe_dirs: List[str],
                    layer_idx: int,
                    model_name_safe: str) -> List[str]:
    found = []
    for d in probe_dirs:
        search_roots = [os.path.join(d, "trained_probes"), d]
        for root in search_roots:
            patterns = [
                os.path.join(root, f"{model_name_safe}_*_layer_{layer_idx}_*.pt"),
                os.path.join(root, f"*_layer_{layer_idx}_*.pt"),
            ]
            for pat in patterns:
                found.extend(glob.glob(pat))

    seen, unique = set(), []
    for p in found:
        ap = os.path.abspath(p)
        if ap not in seen:
            seen.add(ap); unique.append(ap)
    return sorted(unique)


# ════════════════════════════════════════════════════════════════════════════
# SECTION 4 — SHAP COMPUTATION
# ════════════════════════════════════════════════════════════════════════════

class _Float32Wrapper(nn.Module):
    def __init__(self, probe: nn.Module):
        super().__init__()
        self.probe = probe

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return torch.sigmoid(self.probe(x.float()))


def build_background(acts: np.ndarray, labels: np.ndarray,
                     n: int, seed: int, device: str) -> torch.Tensor:
    rng  = np.random.default_rng(seed)
    half = n // 2
    idx0 = np.where(labels < 0.5)[0]
    idx1 = np.where(labels >= 0.5)[0]
    c0   = rng.choice(idx0, size=min(half, len(idx0)), replace=False)
    c1   = rng.choice(idx1, size=min(n - len(c0), len(idx1)), replace=False)
    chosen = np.concatenate([c0, c1])
    bg = torch.tensor(acts[chosen], dtype=torch.float32, device=device)
    print(f"    [background]  n={len(chosen)}  shape={tuple(bg.shape)}  "
          f"class0={len(c0)}  class1={len(c1)}")
    return bg


def compute_shap(probe: nn.Module, background: torch.Tensor,
                 test_acts: np.ndarray, device: str,
                 batch_size: int = 128) -> np.ndarray:
    wrapper   = _Float32Wrapper(probe).to(device)
    explainer = shap.GradientExplainer(wrapper, background)

    batches = []
    for start in range(0, len(test_acts), batch_size):
        chunk = torch.tensor(
            test_acts[start:start + batch_size],
            dtype=torch.float32, device=device
        )
        sv = explainer.shap_values(chunk)
        if isinstance(sv, list): sv = sv[0]
        if isinstance(sv, torch.Tensor): sv = sv.detach().cpu().numpy()
        batches.append(sv.astype(np.float32))

    out = np.concatenate(batches, axis=0)
    print(f"    [shap]  shape={out.shape}  "
          f"mean|sv|={np.abs(out).mean():.5f}  "
          f"max|sv|={np.abs(out).max():.5f}")
    return out


# ════════════════════════════════════════════════════════════════════════════
# SECTION 5 — OUTPUT HELPERS
# ════════════════════════════════════════════════════════════════════════════

def _save(arr: np.ndarray, path: str):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    np.save(path, arr)


def save_scaling_result(shap_vals: np.ndarray, labels: np.ndarray,
                        indices: np.ndarray, out_dir: str, N: int):
    prefix = os.path.join(out_dir, f"N_{N}")
    _save(shap_vals,                 f"{prefix}_shap.npy")
    _save(labels.astype(np.float32), f"{prefix}_labels.npy")
    _save(indices.astype(np.int32),  f"{prefix}_indices.npy")
    print(f"      saved  N={N}  -> {out_dir}/N_{N}_*.npy")


def save_four_class_result(classes: Dict, out_dir: str):
    for cls, (acts, lbls, idx) in classes.items():
        if len(acts) == 0:
            print(f"      [SKIP] class {cls} has 0 samples")
            continue
        _save(acts.astype(np.float32), os.path.join(out_dir, f"{cls}_acts.npy"))
        _save(lbls.astype(np.float32), os.path.join(out_dir, f"{cls}_labels.npy"))
        _save(idx.astype(np.int32),    os.path.join(out_dir, f"{cls}_indices.npy"))
    print(f"      saved four_class acts/labels/indices -> {out_dir}/")


def save_four_class_shap(classes_shap: Dict[str, np.ndarray], out_dir: str):
    for cls, sv in classes_shap.items():
        if sv is None: continue
        _save(sv, os.path.join(out_dir, f"{cls}_shap.npy"))
    print(f"      saved four_class SHAP -> {out_dir}/")


# ════════════════════════════════════════════════════════════════════════════
# SECTION 6 — ANALYSIS RUNNERS
# ════════════════════════════════════════════════════════════════════════════

def run_scaling(probe: nn.Module, background: torch.Tensor,
                test_acts: np.ndarray, test_labels: np.ndarray,
                out_dir: str, sample_sizes: List[int],
                device: str, batch_size: int, seed: int):
    os.makedirs(out_dir, exist_ok=True)
    rng = np.random.default_rng(seed)
    
    # Separate and shuffle indices for each class once to maintain subset property
    idx0 = np.where(test_labels < 0.5)[0]
    idx1 = np.where(test_labels >= 0.5)[0]
    rng.shuffle(idx0)
    rng.shuffle(idx1)

    print(f"  [scaling]  test_acts={test_acts.shape}  sample_sizes={sample_sizes}")
    for N in sample_sizes:
        half = N // 2
        # Ensure we don't exceed available samples for either class
        if half > len(idx0) or (N - half) > len(idx1):
            print(f"    [SKIP] N={N} requires more samples than available in a class "
                  f"(idx0={len(idx0)}, idx1={len(idx1)})")
            continue
            
        # Select N/2 from class 0 and N - N/2 from class 1
        chosen = np.concatenate([idx0[:half], idx1[:N - half]])
        # Shuffle 'chosen' so the batch order isn't always all-zeros then all-ones
        rng.shuffle(chosen)

        print(f"\n    N={N}  class_breakdown: "
              f"label0={(test_labels[chosen]<0.5).sum()}  "
              f"label1={(test_labels[chosen]>=0.5).sum()}")
        
        sv = compute_shap(probe, background, test_acts[chosen], device, batch_size)
        save_scaling_result(sv, test_labels[chosen], chosen, out_dir, N)

def run_four_class(probe: nn.Module, background: torch.Tensor,
                   test_acts: np.ndarray, test_labels: np.ndarray,
                   out_dir: str, device: str, batch_size: int):
    os.makedirs(out_dir, exist_ok=True)
    classes = split_four_classes(test_acts, test_labels)
    save_four_class_result(classes, out_dir)

    shap_by_class: Dict[str, Optional[np.ndarray]] = {}
    for cls, (c_acts, c_lbls, c_idx) in classes.items():
        if len(c_acts) < 2:
            print(f"    [SKIP] class {cls}: only {len(c_acts)} samples")
            shap_by_class[cls] = None
            continue
        print(f"\n    class={cls}  n={len(c_acts)}")
        sv = compute_shap(probe, background, c_acts, device, batch_size)
        shap_by_class[cls] = sv

    save_four_class_shap(shap_by_class, out_dir)


# ════════════════════════════════════════════════════════════════════════════
# SECTION 7 — MAIN ORCHESTRATION
# ════════════════════════════════════════════════════════════════════════════

def process_layer(layer_idx:       int,
                  probe_dirs:      List[str],
                  train_acts_dir:  str,
                  test_tf_dir:     Optional[str],
                  test_eos_dir:    Optional[str],
                  svd_dir:         Optional[str],
                  model_name_safe: str,
                  output_dir:      str,
                  analyses:        List[str],
                  background_size: int,
                  sample_sizes:    List[int],
                  device:          str,
                  shap_batch:      int,
                  seed:            int,
                  unique_only:     bool = False):

    layer_out = os.path.join(output_dir, f"layer_{layer_idx}")
    print(f"\n{'='*70}")
    print(f"  LAYER {layer_idx}")
    print(f"{'='*70}")

    # ── SVD matrix ────────────────────────────────────────────────────────
    svd_proj = load_svd_matrix(svd_dir, layer_idx, device)

    # ── Train acts (background) — always true_false type ─────────────────
    print("\n  Loading TRAIN acts (background) ...")
    train_acts, train_labels = load_acts(
        train_acts_dir, layer_idx,
        unique_only=unique_only, act_type="true_false"
    )
    if svd_proj is not None:
        print(f"    Applying SVD to train acts  {train_acts.shape} -> ", end="")
        train_acts = apply_svd(train_acts, svd_proj)
        print(train_acts.shape)

    background = build_background(train_acts, train_labels, background_size, seed, device)

    # ── T/F test acts ─────────────────────────────────────────────────────
    tf_acts, tf_labels = None, None
    if test_tf_dir is not None:
        print("\n  Loading TEST T/F acts ...")
        tf_acts, tf_labels = load_acts(
            test_tf_dir, layer_idx,
            unique_only=unique_only, act_type="true_false"
        )
        if svd_proj is not None:
            print(f"    Applying SVD to T/F acts  {tf_acts.shape} -> ", end="")
            tf_acts = apply_svd(tf_acts, svd_proj)
            print(tf_acts.shape)

    # ── EOS test acts ─────────────────────────────────────────────────────
    eos_acts, eos_labels = None, None
    if test_eos_dir is not None:
        print("\n  Loading TEST EOS acts ...")
        try:
            eos_acts, eos_labels = load_acts(
                test_eos_dir, layer_idx,
                unique_only=unique_only, act_type="eos"
            )
            if svd_proj is not None:
                print(f"    Applying SVD to EOS acts  {eos_acts.shape} -> ", end="")
                eos_acts = apply_svd(eos_acts, svd_proj)
                print(eos_acts.shape)
        except FileNotFoundError as e:
            print(f"    [WARNING] {e}")

    # ── Probe discovery ───────────────────────────────────────────────────
    ckpt_paths = discover_probes(probe_dirs, layer_idx, model_name_safe)
    if not ckpt_paths:
        print(f"  [SKIP] No probes found for layer {layer_idx}")
        return

    print(f"\n  Found {len(ckpt_paths)} probe(s) for layer {layer_idx}:")
    for i, p in enumerate(ckpt_paths):
        print(f"    [{i}] {p}")

    # ── Per-probe SHAP computation ────────────────────────────────────────
    for probe_idx, ckpt_path in enumerate(ckpt_paths):
        print(f"\n  -- probe {probe_idx} --")
        probe, probe_dim = load_probe(ckpt_path, device)
        print(f"    probe_dim={probe_dim}  ckpt={os.path.basename(ckpt_path)}")

        act_dim = train_acts.shape[1]
        if probe_dim != act_dim:
            print(f"    [SKIP] probe_dim={probe_dim} != acts_dim={act_dim}. "
                  f"{'SVD not applied?' if svd_dir is None else 'Check SVD dim.'}")
            continue

        probe_out = os.path.join(layer_out, f"probe_{probe_idx}")
        os.makedirs(probe_out, exist_ok=True)

        probe_meta = {
            "ckpt_path": os.path.abspath(ckpt_path),
            "probe_dim": probe_dim,
            "probe_idx": probe_idx,
            "layer_idx": layer_idx,
        }
        with open(os.path.join(probe_out, "probe_info.json"), "w") as f:
            json.dump(probe_meta, f, indent=2)

        if "scaling" in analyses and tf_acts is not None:
            print(f"\n    [ANALYSIS: scaling / tf]")
            run_scaling(probe=probe, background=background,
                        test_acts=tf_acts, test_labels=tf_labels,
                        out_dir=os.path.join(probe_out, "scaling"),
                        sample_sizes=sample_sizes, device=device,
                        batch_size=shap_batch, seed=seed)

        if "scaling" in analyses and eos_acts is not None:
            if eos_acts.shape[1] != probe_dim:
                print(f"\n    [SKIP eos_scaling] dim mismatch "
                      f"({eos_acts.shape[1]} vs probe {probe_dim})")
            else:
                print(f"\n    [ANALYSIS: scaling / eos]")
                run_scaling(probe=probe, background=background,
                            test_acts=eos_acts, test_labels=eos_labels,
                            out_dir=os.path.join(probe_out, "eos_scaling"),
                            sample_sizes=sample_sizes, device=device,
                            batch_size=shap_batch, seed=seed)

        if "four_class" in analyses and tf_acts is not None:
            print(f"\n    [ANALYSIS: four_class / tf]")
            run_four_class(probe=probe, background=background,
                           test_acts=tf_acts, test_labels=tf_labels,
                           out_dir=os.path.join(probe_out, "four_class"),
                           device=device, batch_size=shap_batch)

        del probe
        torch.cuda.empty_cache()


# ════════════════════════════════════════════════════════════════════════════
# SECTION 8 — CLI
# ════════════════════════════════════════════════════════════════════════════

def parse_args():
    p = argparse.ArgumentParser(
        description="Compute and save raw SHAP values for non-linear truth probes.",
        formatter_class=argparse.RawTextHelpFormatter,
    )
    p.add_argument("--probe_dirs", nargs="+", required=True,
                   help="One or more directories containing probe checkpoints.")
    p.add_argument("--train_acts_dir", required=True,
                   help="Balanced TRAIN T/F activations for background.")
    p.add_argument("--test_tf_acts_dir", default=None,
                   help="TEST T/F activations.")
    p.add_argument("--test_eos_acts_dir", default=None,
                   help="TEST EOS activations (optional).")
    p.add_argument("--svd_dir", default=None,
                   help="Directory containing SVD projection matrices (optional).")
    p.add_argument("--layers", nargs="+", type=int, required=True,
                   help="Layer indices to analyse.")
    p.add_argument("--analyses", nargs="+",
                   choices=["scaling", "four_class"],
                   default=["scaling", "four_class"],
                   help="Which analyses to run. Default: both.")
    p.add_argument("--output_dir", default="shap_raw",
                   help="Root directory for all saved SHAP arrays.")
    p.add_argument("--background_size", type=int, default=256,
                   help="Number of balanced training samples for SHAP background.")
    p.add_argument("--sample_sizes", nargs="+", type=int,
                   default=[10, 100, 500, 1000, 5000],
                   help="N values for scaling analysis.")
    p.add_argument("--model_name", default="google-gemma-2-2b-it",
                   help="Model name for probe filename matching (/ -> _).")
    p.add_argument("--device",
                   default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument("--shap_batch_size", type=int, default=64,
                   help="Samples per GradientExplainer.shap_values call.")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--unique_only", action="store_true",
                   help="Load (or auto-create) deduplicated unique_only activations.")
    return p.parse_args()


def main():
    args = parse_args()
    model_name_safe = args.model_name.replace("/", "_")
    os.makedirs(args.output_dir, exist_ok=True)

    print("\n" + "="*70)
    print("  SHAP PIPELINE - Non-Linear Truth Probes")
    print("="*70)
    cfg = vars(args)
    col = max(len(k) for k in cfg)
    for k, v in cfg.items():
        print(f"  {k:<{col}} : {v}")
    print("="*70)

    meta = {k: v for k, v in cfg.items()}
    meta["model_name_safe"] = model_name_safe
    with open(os.path.join(args.output_dir, "metadata.json"), "w") as f:
        json.dump(meta, f, indent=2)

    for layer_idx in args.layers:
        try:
            process_layer(
                layer_idx        = layer_idx,
                probe_dirs       = args.probe_dirs,
                train_acts_dir   = args.train_acts_dir,
                test_tf_dir      = args.test_tf_acts_dir,
                test_eos_dir     = args.test_eos_acts_dir,
                svd_dir          = args.svd_dir,
                model_name_safe  = model_name_safe,
                output_dir       = args.output_dir,
                analyses         = args.analyses,
                background_size  = args.background_size,
                sample_sizes     = args.sample_sizes,
                device           = args.device,
                shap_batch       = args.shap_batch_size,
                seed             = args.seed,
                unique_only      = args.unique_only,
            )
        except Exception as e:
            print(f"\n  [ERROR] layer {layer_idx}: {e}")
            import traceback; traceback.print_exc()

    print("\n" + "="*70)
    print(f"  DONE.  Raw SHAP data saved to: {os.path.abspath(args.output_dir)}/")
    print("="*70)

    total_mb = sum(
        os.path.getsize(os.path.join(r, f))
        for r, _, files in os.walk(args.output_dir)
        for f in files
    ) / 1e6
    n_files = sum(len(files) for _, _, files in os.walk(args.output_dir))
    print(f"  Files: {n_files}   Total size: {total_mb:.1f} MB")


if __name__ == "__main__":
    main()
