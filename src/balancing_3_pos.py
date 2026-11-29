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
    Process activation files layer-wise, merge them, balance classes by
    undersampling the majority class, and save one balanced file per layer.

    Expected file pattern:
        layer_<layer_idx>_stmt_<stmt_idx>.pt
    """
    os.makedirs(output_dir, exist_ok=True)

    print(f"Scanning files in: {input_dir}")

    file_pattern = re.compile(r"layer_(\d+)_stmt_(\d+)\.pt")
    layer_files_map = {}

    all_files = glob.glob(os.path.join(input_dir, "*.pt"))

    for filepath in all_files:
        filename = os.path.basename(filepath)
        match = file_pattern.match(filename)

        if not match:
            continue

        layer_idx = int(match.group(1))
        stmt_idx = int(match.group(2))

        if start_layer is not None and layer_idx < start_layer:
            continue

        if layer_idx not in layer_files_map:
            layer_files_map[layer_idx] = []

        layer_files_map[layer_idx].append((stmt_idx, filepath))

    sorted_layers = sorted(layer_files_map.keys())
    print(f"Found {len(sorted_layers)} layers to process.")

    if start_layer is not None:
        print(f"Starting from layer {start_layer}")

    for layer_idx in sorted_layers:
        print(f"\nProcessing Layer {layer_idx}...")

        files_for_layer = sorted(layer_files_map[layer_idx], key=lambda x: x[0])

        activations_list = []
        labels_list = []

        def load_file(filepath):
            try:
                data = torch.load(filepath, map_location="cpu", weights_only=False)
                if isinstance(data, dict):
                    activations = data["activations"]
                    labels = data["labels"]
                else:
                    activations, labels = data
                return filepath, None, activations, labels
            except Exception as e:
                return filepath, str(e), None, None

        with concurrent.futures.ThreadPoolExecutor(max_workers=32) as executor:
            future_to_file = {executor.submit(load_file, fp): fp for _, fp in files_for_layer}
            for future in tqdm(
                concurrent.futures.as_completed(future_to_file),
                total=len(files_for_layer),
                desc=f"Loading Layer {layer_idx}"
            ):
                filepath, error, acts, labels = future.result()
                if error:
                    print(f"Skipping {os.path.basename(filepath)}: {error}")
                elif acts is not None and labels is not None:
                    activations_list.append(acts)
                    labels_list.append(labels)

        if not activations_list:
            print(f"No data loaded for layer {layer_idx}. Skipping.")
            continue

        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        print(f"  Moving tensors to compute device: {device}")

        full_activations = torch.cat(activations_list, dim=0).to(device)
        full_labels = torch.cat(labels_list, dim=0).to(device)

        print("  Balancing classes...")

        class_0_indices = (full_labels == 0).nonzero(as_tuple=True)[0]
        class_1_indices = (full_labels == 1).nonzero(as_tuple=True)[0]

        count_0 = len(class_0_indices)
        count_1 = len(class_1_indices)
        total_before = count_0 + count_1

        if total_before == 0:
            print("  [BEFORE] No data found.")
            continue

        ratio_0 = (count_0 / total_before) * 100
        ratio_1 = (count_1 / total_before) * 100
        print(f"  [BEFORE] Class 0: {count_0} ({ratio_0:.2f}%) | Class 1: {count_1} ({ratio_1:.2f}%)")

        target_count = min(count_0, count_1)

        if target_count == 0:
            print("  [WARNING] One class has 0 samples. Cannot balance.")
            continue

        class_0_indices = class_0_indices.tolist()
        class_1_indices = class_1_indices.tolist()

        if count_0 > count_1:
            kept_0 = random.sample(class_0_indices, target_count)
            kept_1 = class_1_indices
        elif count_1 > count_0:
            kept_0 = class_0_indices
            kept_1 = random.sample(class_1_indices, target_count)
        else:
            kept_0 = class_0_indices
            kept_1 = class_1_indices

        final_indices = kept_0 + kept_1
        final_indices.sort()

        final_indices_tensor = torch.tensor(final_indices, dtype=torch.long, device=device)

        balanced_activations = full_activations[final_indices_tensor]
        balanced_labels = full_labels[final_indices_tensor]

        final_count_0 = (balanced_labels == 0).sum().item()
        final_count_1 = (balanced_labels == 1).sum().item()
        total_after = final_count_0 + final_count_1

        if total_after > 0:
            final_ratio_0 = (final_count_0 / total_after) * 100
            final_ratio_1 = (final_count_1 / total_after) * 100
            print(
                f"  [AFTER]  Class 0: {final_count_0} ({final_ratio_0:.2f}%) | "
                f"Class 1: {final_count_1} ({final_ratio_1:.2f}%)"
            )

        save_path = os.path.join(output_dir, f"layer_{layer_idx}_balanced.pt")
        torch.save(
            {
                "activations": balanced_activations.cpu(),
                "labels": balanced_labels.cpu(),
            },
            save_path,
        )

        print(f"  Saved to {save_path}")


def parse_args():
    parser = argparse.ArgumentParser(
        description="Merge per-statement activation files layer-wise, balance classes, and save balanced tensors."
    )
    parser.add_argument(
        "--input_dir",
        type=str,
        required=True,
        help="Directory containing input .pt activation files.",
    )
    parser.add_argument(
        "--output_dir",
        type=str,
        required=True,
        help="Directory where balanced layer files will be saved.",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=None,
        help="Optional random seed for reproducible undersampling.",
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

    if args.seed is not None:
        random.seed(args.seed)

    process_layers(
        input_dir=args.input_dir,
        output_dir=args.output_dir,
        start_layer=args.start_layer,
    )