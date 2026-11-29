import io
import time
import itertools
import numpy as np

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, TensorDataset
from torch.utils.tensorboard import SummaryWriter

from sklearn.datasets import make_classification
from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    classification_report, 
    accuracy_score, 
    f1_score, 
    confusion_matrix
)

import matplotlib.pyplot as plt
import seaborn as sns
from tqdm import tqdm


# Automatically detect and select the appropriate hardware device
device = "cuda" if torch.cuda.is_available() else "cpu"
print(f"Using device: {device}")


class HParams:
    """
    Hyperparameters configuration class for the probing classifier.
    Contains architecture details, training parameters, and run logging details.
    """
    input_dim = 2304           # Dimensionality of the input feature embeddings (e.g., hidden states)
    hidden_extra = 256         # First hidden layer size
    hidden1 = 64               # Second hidden layer size
    hidden2 = 32               # Third hidden layer size
    output_dim = 1             # Output layer size (1 for binary classification validation)
    
    batch_size = 128           # Batch size for training
    lr = 0.001                 # Base learning rate
    num_epochs = 50            # Total number of training epochs
    warmup_steps = 100         # Number of steps for warm-up learning rate schedule
    
    model_name = 'google-gemma-2-2b-it'  # Foundation model context
    logdir = 'runs/synth'                # Directory for TensorBoard run logs

# Default instance of hyperparameters to be globally accessible
hparams = HParams()


class ProbingNetwork(nn.Module):
    """
    A multi-layer perceptron (MLP) for probing the internal activations of LLMs.
    It takes hidden states as input and outputs a binary classification probability.
    """
    def __init__(self, model_name: str):
        super().__init__()
        self.model_name = model_name
        
        # Define the sequential layers of the network
        self.net = nn.Sequential(
            # First projection
            nn.Linear(hparams.input_dim, hparams.hidden_extra),
            nn.LeakyReLU(),
            # nn.Dropout(p=0.5), # Optional: Dropout for regularization
            
            # Second projection
            nn.Linear(hparams.hidden_extra, hparams.hidden1),
            nn.LeakyReLU(),
            
            # Third projection
            nn.Linear(hparams.hidden1, hparams.hidden2),
            nn.LeakyReLU(),
            
            # Final output mapping to a probability distribution over [0, 1]
            nn.Linear(hparams.hidden2, hparams.output_dim),
            nn.Sigmoid()
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Forward pass for the probing network.
        
        Args:
            x (torch.Tensor): The input batch of activations.
            
        Returns:
            torch.Tensor: The predicted probability scalar.
        """
        return self.net(x)


def lr_lambda(current_step: int) -> float:
    """
    Linear learning rate warmup schedule.
    
    Args:
        current_step (int): The current training step.
        
    Returns:
        float: Multiplier for the learning rate.
    """
    if current_step < hparams.warmup_steps:
        return float(current_step) / float(max(1, hparams.warmup_steps))
    return 1.0


def log_confusion_matrix(writer: SummaryWriter, labels: list, preds: list, epoch: int, class_names: list = ['0', '1']):
    """
    Logs a visual confusion matrix to TensorBoard.
    
    Args:
        writer (SummaryWriter): PyTorch TensorBoard writer instance.
        labels (list or np.ndarray): Ground truth class labels.
        preds (list or np.ndarray): Predicted class labels.
        epoch (int): Current epoch number for global step logging.
        class_names (list of str): Descriptive names for the classes.
    """
    # 1. Compute the strict confusion matrix
    cm = confusion_matrix(labels, preds)
    
    # 2. Render the figure using seaborn for a clean Heatmap
    fig, ax = plt.subplots(figsize=(4, 4))
    sns.heatmap(
        cm, 
        annot=True, 
        fmt="d", 
        cmap="Blues", 
        xticklabels=class_names, 
        yticklabels=class_names
    )
    
    # 3. Add axes formatting and titles
    ax.set_xlabel("Predicted")
    ax.set_ylabel("Actual")
    ax.set_title("Confusion Matrix")
    
    # 4. Save and append to TensorBoard directly
    writer.add_figure("ConfusionMatrix/val", fig, global_step=epoch)
    
    # 5. Prevent overlapping figure references in memory
    plt.close(fig)