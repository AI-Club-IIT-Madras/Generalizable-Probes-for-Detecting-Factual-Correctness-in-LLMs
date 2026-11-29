import os
import glob
import re
import random
import argparse
import concurrent.futures
import torch
from tqdm import tqdm


def process_layers(input_dir, output_dir, start_layer=None):
    """
    Load per-statement activation files, merge them layer-wise,
    undersample the majority class using base/even rows, and save
    balanced tensors for each layer.

    Expected filename format:
        layer_<layer_idx>_stmt_<stmt_idx>.pt

    Expected file contents:
        Either a dict with keys:
            - "activations"
            - "labels"
        or a tuple/list:
            (activations, labels)
    """
    os.makedirs(output_dir, exist_ok=True)

    layer_files_map = {}

    print(f"Scanning files in: {input_dir}")
    pattern = re.compile(r"layer_(\d+)_stmt_(\d+)\.pt")
    all_files = glob.glob(os.path.join(input_dir, "*.pt"))

    for filepath in all_files:
        filename = os.path.basename(filepath)
        match = pattern.match(filename)
        if not match:
            continue

        layer_idx = int(match.group(1))
        stmt_idx = int(match.group(2))

        if start_layer is not None and layer_idx < start_layer:
            continue

        layer_files_map.setdefault(layer_idx, []).append((stmt_idx, filepath))

    sorted_layers = sorted(layer_files_map.keys())
    print(f"Found {len(sorted_layers)} layers to process.")

    if start_layer is not None:
        print(f"Starting from layer {start_layer}")

    for layer_idx in sorted_layers:
        print(f"\nProcessing Layer {layer_idx}...")

        files_to_process = sorted(layer_files_map[layer_idx], key=lambda x: x[0])

        layer_acts_list = []
        layer_labels_list = []

        def load_file(filepath):
            try:
                data = torch.load(filepath, map_location="cpu", weights_only=False)

                if isinstance(data, dict):
                    if "activations" not in data or "labels" not in data:
                        return filepath, "Missing 'activations' or 'labels'", None, None
                    acts = data["activations"]
                    labels = data["labels"]
                elif isinstance(data, (tuple, list)) and len(data) == 2:
                    acts, labels = data
                else:
                    return filepath, "Unsupported file format", None, None

                if not isinstance(acts, torch.Tensor):
                    acts = torch.tensor(acts)
                if not isinstance(labels, torch.Tensor):
                    labels = torch.tensor(labels)

                labels = labels.view(-1)

                if acts.shape[0] != labels.shape[0]:
                    return filepath, f"Activations rows ({acts.shape[0]}) != labels rows ({labels.shape[0]})", None, None

                return filepath, None, acts, labels

            except Exception as e:
                return filepath, str(e), None, None

        # Multithreaded file loading
        with concurrent.futures.ThreadPoolExecutor(max_workers=32) as executor:
            future_to_file = {executor.submit(load_file, fp): fp for _, fp in files_to_process}
            for future in tqdm(
                concurrent.futures.as_completed(future_to_file),
                total=len(files_to_process),
                desc=f"Loading Layer {layer_idx}"
            ):
                filepath, error, acts, labels = future.result()
                if error:
                    print(f"Skipping {os.path.basename(filepath)}: {error}")
                elif acts is not None and labels is not None:
                    layer_acts_list.append(acts)
                    layer_labels_list.append(labels)

        if not layer_acts_list:
            print(f"No valid data loaded for layer {layer_idx}. Skipping.")
            continue

        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        print(f"  Moving tensors to compute device: {device}")

        # Concat on CPU first then bulk transfer (faster than piecemeal transfer)
        full_acts = torch.cat(layer_acts_list, dim=0).to(device)
        full_labels = torch.cat(layer_labels_list, dim=0).view(-1).to(device)

        if full_acts.shape[0] != full_labels.shape[0]:
            print(
                f"Layer {layer_idx} skipped: combined activations rows ({full_acts.shape[0]}) "
                f"!= combined labels rows ({full_labels.shape[0]})"
            )
            continue

        if full_labels.shape[0] % 2 != 0:
            print(
                f"Layer {layer_idx} skipped: total rows ({full_labels.shape[0]}) is odd, "
                f"but balancing assumes row pairs (2k, 2k+1)."
            )
            continue

        print(f"  Combined activations shape: {full_acts.shape}")
        print(f"  Combined labels shape: {full_labels.shape}")

        print("  Balancing classes...")

        # Use only even rows as base statements: 0, 2, 4, ...
        base_labels = full_labels[::2]

        idx_class_0 = (base_labels == 0).nonzero(as_tuple=True)[0]
        idx_class_1 = (base_labels == 1).nonzero(as_tuple=True)[0]

        count_0 = len(idx_class_0)
        count_1 = len(idx_class_1)

        print(f"  Original base counts -> Class 0: {count_0}, Class 1: {count_1}")

        if count_0 == 0 or count_1 == 0:
            print(f"Layer {layer_idx} skipped: one class is missing, cannot balance.")
            continue

        target_count = min(count_0, count_1)

        idx_class_0_list = idx_class_0.tolist()
        idx_class_1_list = idx_class_1.tolist()

        if count_0 > count_1:
            kept_idx_0 = random.sample(idx_class_0_list, target_count)
            kept_idx_1 = idx_class_1_list
        elif count_1 > count_0:
            kept_idx_0 = idx_class_0_list
            kept_idx_1 = random.sample(idx_class_1_list, target_count)
        else:
            kept_idx_0 = idx_class_0_list
            kept_idx_1 = idx_class_1_list

        kept_base_indices = kept_idx_0 + kept_idx_1
        kept_base_indices.sort()

        final_indices = []
        for k in kept_base_indices:
            row_n = 2 * k
            row_n_plus_1 = 2 * k + 1

            if row_n_plus_1 >= full_labels.shape[0]:
                print(f"Skipping incomplete pair at base index {k} in layer {layer_idx}")
                continue

            final_indices.extend([row_n, row_n_plus_1])

        if not final_indices:
            print(f"Layer {layer_idx} skipped: no balanced indices produced.")
            continue

        final_indices_tensor = torch.tensor(final_indices, dtype=torch.long, device=device)

        balanced_acts = full_acts[final_indices_tensor]
        balanced_labels = full_labels[final_indices_tensor]

        print(f"  Balanced activations shape: {balanced_acts.shape}")
        print(f"  Balanced labels shape: {balanced_labels.shape}")

        save_path = os.path.join(output_dir, f"layer_{layer_idx}_balanced.pt")
        torch.save(
            {
                "activations": balanced_acts.cpu(),
                "labels": balanced_labels.cpu(),
            },
            save_path,
        )
        print(f"  Saved to: {save_path}")


def parse_args():
    parser = argparse.ArgumentParser(
        description="Balance layer activation files by undersampling the majority class."
    )
    parser.add_argument(
        "--input_dir",
        type=str,
        required=True,
        help="Directory containing input .pt files named like layer_<layer>_stmt_<idx>.pt",
    )
    parser.add_argument(
        "--output_dir",
        type=str,
        required=True,
        help="Directory where balanced layer files will be saved",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Random seed for reproducible undersampling",
    )
    parser.add_argument(
        "--start_layer",
        type=int,
        default=None,
        help="Optional layer number to start processing from. Layers below this are skipped.",
    )
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    random.seed(args.seed)
    torch.manual_seed(args.seed)

    process_layers(
        input_dir=args.input_dir,
        output_dir=args.output_dir,
        start_layer=args.start_layer,
    )