"""
train.py — Single-probe training loop (H100-optimized)
=======================================================
"""

from __future__ import annotations

import os
import copy
import contextlib
from dataclasses import dataclass
from typing import Optional

import torch as t
import torch.nn as nn
from sklearn.metrics import roc_auc_score
from torch.utils.tensorboard import SummaryWriter

import optuna

from config import ProbeConfig
from model import build_probe

# ── H100 / Ampere+ backend optimizations ──────────────────────────
if t.cuda.is_available():
    t.backends.cudnn.benchmark = True
    t.backends.cuda.matmul.allow_tf32 = True
    t.backends.cudnn.allow_tf32 = True
    t.set_float32_matmul_precision("high")


@dataclass
class ProbeResult:
    probe_type: str
    layer: int
    seed: int
    lr: float
    batch_size: int

    best_val_acc: float = 0.0
    best_val_auc: float = 0.0
    best_val_f1:  float = 0.0
    best_val_prec: float = 0.0
    best_val_recall: float = 0.0
    
    final_val_acc: float = 0.0
    final_val_f1:  float = 0.0

    epochs_trained: int = 0
    early_stopped: bool = False

    checkpoint_path: str = ""
    error: Optional[str] = None
    best_model_state: Optional[dict] = None


class EarlyStopping:
    def __init__(self, patience: int, min_delta: float) -> None:
        self.patience   = patience
        self.min_delta  = min_delta
        self.counter    = 0
        self.best_score: Optional[float] = None
        self.should_stop = False

    def step(self, score: float) -> bool:
        """Returns True if score improved."""
        score = round(float(score), 6)
        improved = (self.best_score is None or score > self.best_score + self.min_delta)
        if improved:
            self.best_score = score
            self.counter = 0
            return True
        else:
            self.counter += 1
            if self.counter >= self.patience:
                self.should_stop = True
            return False


def make_lr_lambda(total_steps: int, warmup_fraction: float):
    import math
    warmup_steps = max(1, int(total_steps * warmup_fraction))
    def lr_lambda(step: int) -> float:
        if step < warmup_steps:
            return step / warmup_steps
        progress = (step - warmup_steps) / max(1, total_steps - warmup_steps)
        return 0.5 * (1.0 + math.cos(math.pi * progress))
    return lr_lambda


def train_probe(
    probe_type: str,
    layer: int,
    seed: int,
    lr: float,
    batch_size: int,
    train_x: t.Tensor,
    train_y: t.Tensor,
    val_x: t.Tensor,
    val_y: t.Tensor,
    cfg: ProbeConfig,
    cuda_stream: Optional[t.cuda.Stream] = None,
    optuna_trial: Optional[optuna.Trial] = None,
) -> ProbeResult:
    
    t.manual_seed(seed)

    device = t.device(cfg.device)
    use_amp = device.type == "cuda"
    context = t.cuda.stream(cuda_stream) if cuda_stream is not None else contextlib.nullcontext()

    probes_dir = os.path.join(cfg.output_dir, cfg.probes_subdir)
    os.makedirs(probes_dir, exist_ok=True)
    
    result = ProbeResult(
        probe_type=probe_type, layer=layer, seed=seed, lr=lr, batch_size=batch_size,
    )

    n_train = train_x.shape[0]
    n_batches_per_epoch = (n_train + batch_size - 1) // batch_size
    total_steps = n_batches_per_epoch * cfg.num_epochs

    with context:
        input_dim = train_x.shape[1]
        model = build_probe(probe_type, input_dim).to(device)
        if cfg.use_compile and device.type == "cuda":
            model = t.compile(model)

    optimizer = t.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4) 
    criterion = nn.BCEWithLogitsLoss()
    
    scheduler = t.optim.lr_scheduler.LambdaLR(
        optimizer, lr_lambda=make_lr_lambda(total_steps, cfg.warmup_fraction)
    )

    early_stopper = EarlyStopping(patience=cfg.patience, min_delta=cfg.min_delta)

    trial_id = optuna_trial.number if optuna_trial else 0

    run = None
    if cfg.use_wandb:
        import wandb
        run = wandb.init(
            entity=cfg.wandb_entity,
            project=cfg.wandb_project,
            name=f"{cfg.run_name(probe_type, layer, input_dim)}_trial{trial_id}",
            group=f"{cfg.model_name_safe()}_L{layer}_{probe_type}",
            config={
                "probe_type": probe_type, "layer": layer, "seed": seed,
                "lr": lr, "batch_size": batch_size, "num_epochs": cfg.num_epochs,
            },
            reinit=True,
        )

    writer = None
    if cfg.use_tensorboard:
        tb_logdir = os.path.join(cfg.logdir, f"{probe_type}_L{layer}_S{seed}_lr{lr}_bs{batch_size}")
        writer = SummaryWriter(log_dir=tb_logdir)
        
    offline_history = []

    try:
        for epoch in range(cfg.num_epochs):

            train_loss, train_logits, train_labels = _run_epoch(
                model, train_x, train_y, batch_size,
                criterion, optimizer, scheduler, device, context, use_amp,
                is_train=True,
            )

            val_loss, val_logits, val_labels = _run_epoch(
                model, val_x, val_y, batch_size,
                criterion, None, None, device, context, use_amp,
                is_train=False,
            )

            # ── GPU-side metric computation ──────────────────────
            with t.no_grad():
                # Threshold logits at 0 (equivalent to sigmoid > 0.5)
                train_preds = (train_logits > 0.0).long()
                val_preds   = (val_logits > 0.0).long()
                val_labels_l = val_labels.long()

                train_acc = (train_preds == train_labels.long()).float().mean().item()
                val_acc   = (val_preds == val_labels_l).float().mean().item()

                # Precision, Recall, F1 — entirely on GPU
                tp = ((val_preds == 1) & (val_labels_l == 1)).sum().float()
                fp = ((val_preds == 1) & (val_labels_l == 0)).sum().float()
                fn = ((val_preds == 0) & (val_labels_l == 1)).sum().float()
                val_prec = (tp / (tp + fp + 1e-8)).item()
                val_rec  = (tp / (tp + fn + 1e-8)).item()
                val_f1   = (2 * tp / (2 * tp + fp + fn + 1e-8)).item()

                # AUC still needs sklearn — single CPU transfer per epoch
                n_unique = val_labels_l.unique().numel()
                if n_unique > 1:
                    val_probs_cpu = t.sigmoid(val_logits).float().view(-1).cpu().numpy()
                    val_labels_cpu = val_labels_l.view(-1).cpu().numpy()
                    val_auc = roc_auc_score(val_labels_cpu, val_probs_cpu)
                else:
                    val_auc = 0.0

            # Using AUROC as the primary optimization target metric.
            primary_metric = val_auc

            if run is not None:
                run.log({
                    "epoch": epoch, "loss/train": train_loss, "loss/val": val_loss,
                    "acc/train": train_acc, "acc/val": val_acc, "auc/val": val_auc,
                    "f1/val": val_f1, "prec/val": val_prec, "rec/val": val_rec,
                    "lr": scheduler.get_last_lr()[0],
                })

            if writer is not None:
                writer.add_scalar("Loss/train", train_loss, epoch)
                writer.add_scalar("Loss/val",   val_loss,   epoch)
                writer.add_scalar("AUC/val",    val_auc,    epoch)
                writer.add_scalar("F1/val",     val_f1,     epoch)
                writer.add_scalar("LR", scheduler.get_last_lr()[0], epoch)
                
            offline_history.append({
                "epoch": epoch, "loss_train": train_loss, "loss_val": val_loss,
                "acc_train": train_acc, "acc_val": val_acc, "auc_val": float(val_auc),
                "f1_val": val_f1, "prec_val": val_prec, "rec_val": val_rec,
                "lr": scheduler.get_last_lr()[0]
            })

            result.epochs_trained = epoch + 1
            result.final_val_acc  = val_acc
            result.final_val_f1   = val_f1
            
            if early_stopper.step(score=primary_metric):
                # Improved
                result.best_val_acc = val_acc
                result.best_val_auc = val_auc
                result.best_val_f1  = val_f1
                result.best_val_prec = val_prec
                result.best_val_recall = val_rec
                result.best_model_state = copy.deepcopy(model.state_dict())

            if optuna_trial is not None:
                optuna_trial.report(primary_metric, epoch)
                if optuna_trial.should_prune():
                    if run is not None: run.finish(quiet=True)
                    if writer is not None: writer.close()
                    raise optuna.exceptions.TrialPruned()

            if early_stopper.should_stop:
                result.early_stopped = True
                break

    except optuna.exceptions.TrialPruned:
        raise
    except Exception as exc:
        result.error = str(exc)
        print(f"[{probe_type} L{layer} S{seed}] ERROR: {exc}")

    finally:
        if run is not None: run.finish(quiet=True)
        if writer is not None: writer.close()
        
        try:
            import json
            curves_dir = os.path.join(cfg.output_dir, "training_curves")
            os.makedirs(curves_dir, exist_ok=True)
            out_file = os.path.join(curves_dir, f"{cfg.model_name_safe()}_L{layer}_{probe_type}_trial{trial_id}.json")
            with open(out_file, "w") as f:
                json.dump(offline_history, f, indent=2)
        except Exception as e:
            print(f"Failed to save offline curves: {e}")

    return result


def _run_epoch(model, data_x, data_y, batch_size, criterion, optimizer, scheduler,
               device, context, use_amp, is_train):
    """Run one epoch using manual GPU batching (no DataLoader overhead)."""
    model.train(is_train)
    total_loss = 0.0
    all_logits: list[t.Tensor] = []
    all_labels: list[t.Tensor] = []
    n_batches = 0

    grad_context = t.enable_grad() if is_train else t.no_grad()

    with context, grad_context:
        n = data_x.shape[0]
        idx = t.randperm(n, device=data_x.device) if is_train else t.arange(n, device=data_x.device)

        for i in range(0, n, batch_size):
            batch_idx = idx[i:i + batch_size]
            x_batch = data_x[batch_idx].to(device, non_blocking=True)
            y_batch = data_y[batch_idx].to(device, non_blocking=True)

            with t.amp.autocast("cuda", dtype=t.bfloat16, enabled=use_amp):
                logits = model(x_batch)
                if logits.shape != y_batch.shape:
                    y_batch = y_batch.view_as(logits)
                loss = criterion(logits, y_batch)

            if is_train:
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                optimizer.step()
                scheduler.step()

            total_loss += loss.item()
            n_batches += 1

            # Accumulate on GPU in float32 for accurate metrics
            all_logits.append(logits.detach().float())
            all_labels.append(y_batch.detach().float())

    avg_loss = total_loss / max(n_batches, 1)
    return avg_loss, t.cat(all_logits), t.cat(all_labels)
