import os
import glob
import time
import psutil
import torch as t
import wandb
from tqdm import tqdm
from sklearn.metrics import accuracy_score, classification_report, f1_score
from torch.utils.data import DataLoader, TensorDataset
from torch.utils.tensorboard import SummaryWriter

from model import ProbingNetwork, hparams, log_confusion_matrix, lr_lambda
from utils import load_activations, load_preprojected_dataset

def train_probing_network(output_dir, train_layers, device, project=False):
    """
    Train a probing network for each specified layer.

    Default:
        project = False
        -> the neural net is trained in the transformer's neuron basis

    If project = True:
        -> the neural net is trained in an SVD basis, which could be:
           - precomputed SVD-projected activations, or
           - raw activations projected on-the-fly using saved projection matrices
    """

    # ---------------------------------------------------------------------
    # Helpers for logging system memory usage
    # ---------------------------------------------------------------------
    def get_ram_usage_gb():
        mem = psutil.virtual_memory()
        used_gb = mem.used / (1024 ** 3)
        total_gb = mem.total / (1024 ** 3)
        return used_gb, total_gb

    def get_vram_usage_gb(device=0):
        used = t.cuda.memory_allocated(device) / (1024 ** 3)
        reserved = t.cuda.memory_reserved(device) / (1024 ** 3)
        total = t.cuda.get_device_properties(device).total_memory / (1024 ** 3)
        return used, reserved, total

    def log_memory(step=None):
        used_ram, total_ram = get_ram_usage_gb()
        used_vram, reserved_vram, total_vram = get_vram_usage_gb()

        run.log(
            {
                "RAM_used_GB": used_ram,
                "VRAM_used_GB": used_vram,
                "VRAM_reserved_GB": reserved_vram,
            },
            step=step,
        )

    # ---------------------------------------------------------------------
    # Early stopping based on validation accuracy
    # ---------------------------------------------------------------------
    class EarlyStopping:
        global l_idx

        def __init__(self, patience=5, save_path="checkpoint.pt", delta=0.0):
            """
            patience : be patient with violation for this many epochs
            save_path : where the model is stored if stopped
            delta : minimum accuracy improvement required to reset patience
            """
            self.patience = patience
            self.save_path = save_path
            self.delta = delta
            self.counter = 0
            self.best_score = None
            self.early_stop = False

        def __call__(self, val_acc, model, optimizer, epoch, hparams=None):
            # Round accuracy to 4 decimals only if it is in [0, 1]
            if 0 <= val_acc <= 1:
                score = round(val_acc, 4)
            else:
                score = val_acc

            if self.best_score is None or score > self.best_score + self.delta:
                self.best_score = score
                self.counter = 0
                t.save(
                    {
                        "epoch": epoch,
                        "model_state_dict": model.state_dict(),
                        "optimizer_state_dict": optimizer.state_dict(),
                        "hparams": hparams,
                    },
                    self.save_path,
                )
            else:
                self.counter += 1
                if self.counter >= self.patience:
                    self.early_stop = True

    # ---------------------------------------------------------------------
    # Directory setup
    # ---------------------------------------------------------------------
    model_name_safe = hparams.model_name.replace("/", "_")

    activations_dir = os.path.join(output_dir, "activations_balanced/")
    val_activations_dir = os.path.join(output_dir, "validation/activations/")

    # projected_dir = os.path.join(output_dir, 'activations/activations_svd_2304/activations_balanced')

    # ------------------------- this line was changed, please undo as required! -----------------------------------------------
    projected_dir = os.path.join(output_dir, "activations_balanced/")
    val_projected_dir = os.path.join(output_dir, "validation_activations/")
    # --------------------------------------------------------------------------------------------------------------------------

    probes_dir = os.path.join(output_dir, "trained_probes")
    os.makedirs(probes_dir, exist_ok=True)

    print("Train activations are being used from here: ", projected_dir)
    print("Validation activations are being used from here: ", val_projected_dir)

    # ---------------------------------------------------------------------
    # Train one probe per requested layer
    # ---------------------------------------------------------------------
    for l_idx in tqdm(train_layers, desc=f"Training probe per layer at {probes_dir}"):

        # -----------------------------------------------------------------
        # Load dataset for this layer
        # -----------------------------------------------------------------
        if (
            os.path.exists(projected_dir)
            and os.path.exists(val_projected_dir)
            and glob.glob(os.path.join(projected_dir, f"layer_{l_idx}_balanced.pt"))
            and glob.glob(os.path.join(val_projected_dir, f"layer_{l_idx}_balanced.pt"))
        ):
            print("Loading pre-projected acts")
            dataset_train = load_preprojected_dataset(projected_dir, l_idx)
            dataset_val = load_preprojected_dataset(val_projected_dir, l_idx)
            print(
                f"Found existing projections in {os.path.join(projected_dir, f'layer_{l_idx}_balanced.pt')}" 
            )
        else:
            dataset_train = load_activations(activations_dir, l_idx, device, project)
            dataset_val = load_activations(val_activations_dir, l_idx, device, project)

        if (dataset_train or dataset_val) is None:
            print(f"No data for layer {l_idx}. Skipping.")
            continue

        # -----------------------------------------------------------------
        # Prepare train/validation tensors and loaders
        # -----------------------------------------------------------------
        x_data, y_data = dataset_train.tensors
        x_val, y_val = dataset_val.tensors

        x_train_t = t.tensor(x_data, dtype=x_data.dtype)
        x_test_t = t.tensor(x_val, dtype=x_data.dtype)
        y_train_t = t.tensor(y_data, dtype=y_data.dtype).unsqueeze(1)
        y_test_t = t.tensor(y_val, dtype=y_data.dtype).unsqueeze(1)

        train_ds = TensorDataset(x_train_t, y_train_t)
        val_ds = TensorDataset(x_test_t, y_test_t)

        train_loader = DataLoader(
            train_ds, batch_size=hparams.batch_size, shuffle=True
        )
        val_loader = DataLoader(val_ds, batch_size=hparams.batch_size, shuffle=True)

        hparams.total_steps = len(train_loader) * hparams.num_epochs

        # Model-agnostic checkpoint naming using feature dimension
        probe_dim = x_train_t.shape[1]
        checkpoint_name = f"{model_name_safe}_probe_model_layer_{l_idx}_{probe_dim}d.pt"
        checkpoint_path = os.path.join(probes_dir, checkpoint_name)

        early_stopper = EarlyStopping(
            patience=10,
            save_path=checkpoint_path,
        )

        # -----------------------------------------------------------------
        # Model / optimizer / scheduler / logging setup
        # -----------------------------------------------------------------
        model = ProbingNetwork(hparams.model_name).to(device)
        optimizer = t.optim.AdamW(model.parameters(), lr=hparams.lr)
        criterion = t.nn.BCELoss()
        scheduler = t.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)
        writer = SummaryWriter(log_dir=hparams.logdir)

        # -----------------------------------------------------------------
        # Try resuming from an existing checkpoint
        # -----------------------------------------------------------------
        try:
            print("probe file path: ", checkpoint_path)
            checkpoint = t.load(checkpoint_path, map_location="cpu")
            model.load_state_dict(checkpoint["model_state_dict"])
            optimizer.load_state_dict(checkpoint["optimizer_state_dict"])
            start_epochs = checkpoint["epoch"]

            print(
                f"\n--- Training probe for Layer {l_idx} from epoch {start_epochs}. Existing train files found ---"
            )
            step = 0

        except:
            start_epochs = 0
            print(
                f"\n--- Training probe for Layer {l_idx} from start. No existing train files found ---"
            )
            step = 0

        # -----------------------------------------------------------------
        # Main training loop
        # -----------------------------------------------------------------
        for epoch in range(hparams.num_epochs - start_epochs):
            config = {
                "layer": l_idx,
                "learning_rate": hparams.lr,
                "epochs": hparams.num_epochs,
                "probe_type": "trained-nn",
                "batch_size": hparams.batch_size,
                "model_name": hparams.model_name,
                "probe_dim": probe_dim,
            }

            run_name = (
                f"{model_name_safe}_layer_{config['layer']}_"
                f"{config['probe_type']}_lr_{config['learning_rate']}_"
                f"bs_{config['batch_size']}_{config['probe_dim']}d"
            )

            run = wandb.init(
                entity="jerrycloud3316-ai-club-iit-madras",
                project="probe-training",
                name=run_name,
                group=f"{model_name_safe}_epochs_{config['epochs']}",
                config=config,
            )

            epoch_loss = 0.0
            train_labels = []
            train_preds = []

            model.train()
            start_time = time.time()

            pbar = tqdm(
                train_loader,
                desc=f"Epoch {epoch + start_epochs + 1}/{hparams.num_epochs} [Training]",
                leave=False,
            )

            for X_batch, y_batch in pbar:
                try:
                    progress = pbar.n / pbar.total

                    if progress * 100 // 10 == 0:
                        t.save(
                            {
                                "model_state_dict": model.state_dict(),
                                "hparams": hparams,
                                "optimizer_state_dict": optimizer.state_dict(),
                                "epoch": epoch,
                            },
                            checkpoint_path,
                        )
                        print(f"model saved for this epoch at {progress * 100}% progress")

                    X_batch, y_batch = X_batch.to(t.float32), y_batch.to(t.float32)
                    X_batch, y_batch = X_batch.to(device), y_batch.to(device)

                    optimizer.zero_grad()
                    outputs = model(X_batch)

                    # ----------------------------- hacky ----------------------------------------------------------
                    if outputs.shape != y_batch.shape:
                        y_batch = y_batch.reshape(outputs.shape)
                    # --------------------------------hacky ------------------------------------------------------

                    loss = criterion(outputs, y_batch)
                    loss.backward()
                    optimizer.step()

                    if scheduler.get_last_lr()[0] < hparams.lr:
                        scheduler.step()

                    pbar.set_postfix(
                        {
                            "loss": loss.item(),
                            "lr": f"{scheduler.get_last_lr()[0]:.6f}",
                        }
                    )

                    current_loss = loss.item()
                    epoch_loss += current_loss

                    preds = (outputs > 0.5).float()
                    train_preds.extend(preds.cpu().numpy())
                    train_labels.extend(y_batch.cpu().numpy())

                    step += 1

                    batch_acc = accuracy_score(
                        y_batch.cpu().numpy(), preds.cpu().numpy()
                    )
                    batch_f1 = f1_score(y_batch.cpu().numpy(), preds.cpu().numpy())

                    run.log(
                        {
                            "loss/train": current_loss,
                            "acc/train": batch_acc,
                            "f1/train": batch_f1,
                            "learning-rate": scheduler.get_last_lr()[0],
                        }
                    )

                    log_memory()

                except KeyboardInterrupt:
                    t.save(
                        {
                            "model_state_dict": model.state_dict(),
                            "hparams": hparams,
                            "optimizer_state_dict": optimizer.state_dict(),
                            "epoch": epoch,
                        },
                        checkpoint_path,
                    )
                    print("Keyboard Interrupt, model saved")

            # -----------------------------------------------------------------
            # End-of-epoch training metrics
            # -----------------------------------------------------------------
            train_acc = accuracy_score(train_labels, train_preds)
            train_f1 = f1_score(train_labels, train_preds)
            avg_train_loss = epoch_loss / len(train_loader)

            elapsed = time.time() - start_time
            est_remaining = (hparams.num_epochs - (epoch + 1)) * elapsed

            print(
                f"\nEpoch {epoch + 1} completed in {elapsed:.2f}s | Estimated time remaining: {est_remaining:.2f}s"
            )
            print(f"Train Accuracy: {train_acc:.4f} | F1: {train_f1:.4f}")

            run.log(
                {
                    "loss/train": avg_train_loss,
                    "acc/train": train_acc,
                    "f1/train": train_f1,
                    "learning-rate": scheduler.get_last_lr()[0],
                }
            )

            writer.add_scalar("Loss/train", avg_train_loss, epoch)
            writer.add_scalar("Accuracy/train", train_acc, epoch)
            writer.add_scalar("F1/train", train_f1, epoch)
            writer.add_scalar("LR", scheduler.get_last_lr()[0], epoch)

            t.save(
                {
                    "model_state_dict": model.state_dict(),
                    "hparams": hparams,
                    "optimizer_state_dict": optimizer.state_dict(),
                    "epoch": epoch,
                },
                checkpoint_path,
            )

            # -----------------------------------------------------------------
            # Validation
            # -----------------------------------------------------------------
            model.eval()
            val_preds = []
            val_labels = []
            val_loss, correct, total = 0, 0, 0

            with t.no_grad():
                val_pbar = tqdm(
                    val_loader,
                    desc=f"Epoch {epoch + 1}/{hparams.num_epochs} [Validation]",
                    leave=False,
                )

                for X_batch, y_batch in val_pbar:
                    X_batch, y_batch = X_batch.to(t.float32), y_batch.to(t.float32)
                    X_batch, y_batch = X_batch.to(device), y_batch.to(device)

                    outputs = model(X_batch)

                    # ----------------------------- hacky ----------------------------------------------------------
                    if outputs.shape != y_batch.shape:
                        y_batch = y_batch.reshape(outputs.shape)
                    # --------------------------------hacky ------------------------------------------------------

                    current_loss = criterion(outputs, y_batch).item()
                    val_loss += current_loss

                    preds = (outputs > 0.5).float()

                    total += y_batch.size(0)
                    correct += (preds == y_batch).sum().item()

                    val_preds.extend(preds.cpu().numpy())
                    val_labels.extend(y_batch.cpu().numpy())

                    val_pbar.set_postfix({"val_loss": f"{current_loss:.4f}"})

                    batch_acc = accuracy_score(
                        y_batch.cpu().numpy(), preds.cpu().numpy()
                    )
                    batch_f1 = f1_score(y_batch.cpu().numpy(), preds.cpu().numpy())

                    run.log(
                        {
                            "loss/val_batch": current_loss,
                            "acc/val_batch": batch_acc,
                            "f1/val_batch": batch_f1,
                        }
                    )

            val_acc = accuracy_score(val_labels, val_preds)
            val_f1 = f1_score(val_labels, val_preds)
            avg_val_loss = val_loss / len(val_loader)

            # Early stopping now uses validation accuracy instead of validation loss
            early_stopper(val_acc, model, optimizer, epoch, hparams)

            if early_stopper.early_stop:
                print(f"Early stopping at epoch {epoch}")
                break

            print(
                f"Layer {l_idx} | Epoch {epoch + 1} | Val Loss: {avg_val_loss:.4f} | Val Acc: {correct / total:.4f}"
            )
            print(f"Val Accuracy: {val_acc:.4f} | F1: {val_f1:.4f}")
            print(
                "Classification Report:\n",
                classification_report(val_labels, val_preds, digits=4),
            )

            writer.add_scalar("Loss/val", avg_val_loss, epoch)
            writer.add_scalar("Accuracy/val", val_acc, epoch)
            writer.add_scalar("F1/val", val_f1, epoch)

            run.log(
                {
                    "Loss/val": avg_val_loss,
                    "accuracy_val": val_acc,
                    "f1_val": val_f1,
                }
            )

            log_confusion_matrix(writer, val_labels, val_preds, epoch)

            run.finish()

        writer.close()
        t.save(model.state_dict(), checkpoint_path)
