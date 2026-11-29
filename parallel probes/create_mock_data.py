import torch
import os

os.makedirs("mock_fs/true_false/activations/gemma-2-2b-it", exist_ok=True)
os.makedirs("mock_fs/val_true_false/activations/gemma-2-2b-it", exist_ok=True)
os.makedirs("mock_fs/eval_data/activations/gemma-2-2b-it", exist_ok=True)

# Layer 0 (normal)
x = torch.randn(10, 2304)
y = torch.randint(0, 2, (10,))
torch.save({"activations": x, "labels": y}, "mock_fs/true_false/activations/gemma-2-2b-it/layer_0_stmt_0.pt")
torch.save({"activations": x, "labels": y}, "mock_fs/val_true_false/activations/gemma-2-2b-it/layer_0_stmt_0.pt")

# Layer 1 shape mismatch
x_bad = torch.randn(10, 1024)
torch.save({"activations": x_bad, "labels": y}, "mock_fs/true_false/activations/gemma-2-2b-it/layer_1_stmt_0.pt")
torch.save({"activations": x_bad, "labels": y}, "mock_fs/val_true_false/activations/gemma-2-2b-it/layer_1_stmt_0.pt")

# Layer 2 (missing completely)

# Layer 3 (val missing - will be skipped)
torch.save({"activations": x, "labels": y}, "mock_fs/true_false/activations/gemma-2-2b-it/layer_3_stmt_0.pt")
