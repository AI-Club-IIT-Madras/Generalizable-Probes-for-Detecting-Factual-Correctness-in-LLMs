#!/usr/bin/env python3
"""
save_unique_only_to_drive.py

Copies the `unique_only/` activation directories produced by eval_pipeline.py
back to Google Drive so they can be reused without re-extracting raw shards.

Usage (from bash cell in Colab):
    python scripts/save_unique_only_to_drive.py --splits triviaqa_tf triviaqa_eos

Env vars respected:
    ACTS_BASE           default: /content/activations
    DRIVE_UNIQUE_ROOT   default: /content/drive/MyDrive/Viveka_Jayden/Gemma_IN2/unique_only_acts
"""

import argparse
import glob
import os
import shutil

ACTS_BASE         = os.environ.get("ACTS_BASE",        "/content/activations")
DRIVE_UNIQUE_ROOT = os.environ.get("DRIVE_UNIQUE_ROOT",
                                   "/content/drive/MyDrive/Viveka_Jayden/Gemma_IN2/unique_only_acts")


def save_unique_only(split: str) -> bool:
    """
    Find the unique_only/ directory for *split* (handles nested unzip paths)
    and copy it to Drive.  Returns True if saved, False if not found.
    """
    base = os.path.join(ACTS_BASE, split)

    # Try all unique_only dirs at any depth (the resolve step may have nested it)
    candidates = glob.glob(os.path.join(base, "**", "unique_only"), recursive=True)
    # Also check the root in case it was placed directly
    direct = os.path.join(base, "unique_only")
    if os.path.isdir(direct) and direct not in candidates:
        candidates.insert(0, direct)

    for src in candidates:
        if not os.path.isdir(src):
            continue
        dst = os.path.join(DRIVE_UNIQUE_ROOT, split, "unique_only")
        os.makedirs(os.path.dirname(dst), exist_ok=True)
        shutil.copytree(src, dst, dirs_exist_ok=True)
        n = sum(1 for _ in glob.glob(os.path.join(dst, "*.pt")))
        print(f"  [saved] {split}/unique_only  ({n} .pt files)  →  {dst}", flush=True)
        return True

    print(f"  [skip]  no unique_only found for {split} in {base}", flush=True)
    return False


def main():
    parser = argparse.ArgumentParser(description="Save unique_only acts to Drive")
    parser.add_argument("--splits", nargs="+", required=True,
                        help="Split names, e.g. triviaqa_tf triviaqa_eos halueval_tf ...")
    args = parser.parse_args()

    print(f"\nSaving unique_only activations to Drive: {DRIVE_UNIQUE_ROOT}", flush=True)
    for split in args.splits:
        save_unique_only(split)
    print("Done.", flush=True)


if __name__ == "__main__":
    main()
