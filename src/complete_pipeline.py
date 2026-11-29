import argparse
import glob
import os
import random
import time

import pandas as pd
import psutil
import torch as t
import torch.nn.functional as F
import wandb
from sklearn.metrics import (accuracy_score, classification_report,
                             confusion_matrix, f1_score)
from sklearn.model_selection import train_test_split
from torch.utils.data import DataLoader, TensorDataset
from torch.utils.tensorboard import SummaryWriter
from tqdm import tqdm
from transformers import AutoTokenizer

from model import ProbingNetwork, hparams, log_confusion_matrix, lr_lambda
from generate_and_activate import (
    generate_and_label_answers, 
    get_truth_probe_activations_at_true_false, 
    get_truth_probe_activations_at_eos,
    get_truth_probe_activations_at_3pos
)
from utils import load_model, load_statements, load_activations, load_preprojected_dataset
from perform_svd import perform_global_svd
from train import train_probing_network


# load_activations and load_preprojected_dataset are mapped from utils.py


# train_probing_network is imported from train.py


if __name__ == '__main__':

    parser = argparse.ArgumentParser(
        description="Run a multi-stage pipeline to generate data, extract activations, run SVD, and train a truth probe."
    )
    
    # ---------------------------------------------------------
    # Core Arguments
    # ---------------------------------------------------------
    parser.add_argument('--dataset_path', type=str, required=True, 
                        help="Path to the dataset CSV file.")
    parser.add_argument('--model_repo_id', type=str, required=True, default='google/gemma-2-2b-it', 
                        help="Hugging Face model repository ID.")
    parser.add_argument('--device', type=str, default='cuda' if t.cuda.is_available() else 'cpu',
                        help="Device to run operations on (e.g., 'cuda' or 'cpu').")

    # ---------------------------------------------------------
    # Pipeline Stage Control
    # ---------------------------------------------------------
    parser.add_argument('--stage', type=str, choices=['generate', 'activate', 'svd', 'train', 'all'], default='all',
                        help="Which stage of the probing pipeline to run.")

    # ---------------------------------------------------------
    # Arguments for Parallelization and Slicing
    # ---------------------------------------------------------
    parser.add_argument('--start_index', type=int, default=0, 
                        help="The starting row index of the dataset to process.")
    parser.add_argument('--end_index', type=int, default=None, 
                        help="The ending row index of the dataset to process (exclusive). Processes to the end if not specified.")
    parser.add_argument('--gen_batch_size', type=int, default=1, 
                        help="Number of statements to process in parallel during generation.")
    
    # ---------------------------------------------------------
    # Generation Arguments
    # ---------------------------------------------------------
    parser.add_argument('--temperature', type=float, default=0.7, 
                        help="The temperature for generating completions.")
    parser.add_argument('--top_p', type=float, default=0.9, 
                        help="Nucleus sampling threshold.")
    parser.add_argument('--max_new_tokens', default=64, type=int, 
                        help="Max number of tokens to generate. Specify -1 for no truncation.")
    
    # ---------------------------------------------------------
    # Configuration Arguments
    # ---------------------------------------------------------
    parser.add_argument('--layers', nargs='+', type=int, default=[-1], 
                        help="List of layer indices to probe. -1 computes for all layers.")
    parser.add_argument('--probe_output_dir', type=str, default='current_run', 
                        help="Directory to save generated data and activations.")
    parser.add_argument('--num_generations', type=int, default=32, 
                        help="Number of answers to generate per statement for probing.")
    parser.add_argument('--generations_file', type=str, default=None, 
                        help="Name of the JSON file containing generated answers.")
    parser.add_argument('--generations_dir', type=str, default=None, 
                        help="Directory where the generations .json file is logically stored.")
    parser.add_argument('--activation_type', type=str, choices=['true_false', 'eos', '3_pos'], default='true_false',
                        help="Which activation collection method to use: 'true_false' splits, 'eos' appended or '3_pos'.")

    # ---------------------------------------------------------
    # SVD & Training Arguments
    # ---------------------------------------------------------
    parser.add_argument('--project', type=bool, default=False, 
                        help="Toggle between training probes in transformer neuron basis or SVD basis.")
    parser.add_argument('--svd_layers', nargs='+', type=int, 
                        help="Layers for 'svd' stage.")
    parser.add_argument('--train_layers', nargs='+', type=int, 
                        help="Layers for 'train' stage.")
    parser.add_argument('--svd_dim', type=int, default=576,
                        help="Dimensionality configuration for PCA/SVD extraction.")

    # --- Parse the Arguments ---
    args = parser.parse_args()
    
    # Sync core setup
    hparams.model_name = args.model_repo_id
    output_dir = args.probe_output_dir
    print(f"[{args.max_new_tokens}] Max New Tokens configuration")
    print(f"Configured Output Directory: {output_dir}")
    print(f"Loading model: {args.model_repo_id}...")

    # Load generation insights globally to ensure `len_list` behaves across stages
    len_list = []
    if args.generations_dir and args.generations_file:
        file_path = os.path.join(args.generations_dir, args.generations_file)
        if os.path.exists(file_path):
            df_unique = pd.read_json(file_path)
            row = df_unique.loc["generated_answers"]
            len_list = row.apply(len).tolist()
            avg = sum(len_list) / len(len_list)

            print(f"Number of questions parsed: {len(len_list)}")
            print(f"Average number of unique answers per question: {avg:.2f}")
        else:
            print(f"Warning: Generations cache not found at {file_path}. Proceeding carefully.")

    # ---------------------------------------------------------
    # Stage Handling
    # ---------------------------------------------------------
    if args.stage in ['generate', 'activate', 'all']:
        
        # Load the base model conditionally based on generation/activation requirements
        if args.stage == 'generate':
            tokenizer, model, layer_modules = load_model(args.model_repo_id, args.device, use_transformer_lens=False)
        elif args.stage == 'activate':
            tokenizer, model, layer_modules = load_model(args.model_repo_id, args.device, use_transformer_lens=True)
            if -1 in args.layers:
                args.layers = list(range(0, model.cfg.n_layers))
                num_layers = len(layer_modules)
        elif args.stage == 'all':
            raise NotImplementedError("The 'all' unified stage load pipeline isn't fully implemented.")

        # Load foundational dataset constraints
        print(f"Loading dataset from: {args.dataset_path}")
        df, all_statements, all_correct_answers = load_statements(args.dataset_path)

        start = args.start_index
        end = args.end_index if args.end_index is not None else len(all_statements)  # Processes entirely if None
        statements_to_process = all_statements[start:end]
        answers_to_process = all_correct_answers[start:end]
        batch_size = args.gen_batch_size

        # GENERATE STAGE
        if args.stage in ['generate', 'all']:
            for start_idx in range(0, len(statements_to_process), batch_size):
                end_idx = min(start_idx + batch_size, len(statements_to_process))
                batch_statements = statements_to_process[start_idx:end_idx]
                batch_answers = answers_to_process[start_idx:end_idx]

                generate_and_label_answers(
                    statements=batch_statements,
                    correct_answers=batch_answers,
                    tokenizer=tokenizer,
                    model=model,
                    device=args.device,
                    max_new_tokens=args.max_new_tokens,
                    num_generations=args.num_generations,
                    output_dir=args.probe_output_dir,
                    temperature=args.temperature,
                    top_p=args.top_p
                )

        # ACTIVATE STAGE
        if args.stage in ['activate', 'all']:
            for start_idx in tqdm(
                range(0, len(statements_to_process), batch_size), 
                total=len(statements_to_process)//batch_size + 1,
                desc="Iterating overarching batches for activation"
            ):
                end_idx = min(start_idx + batch_size, len(statements_to_process))
                batch_statements = statements_to_process[start_idx:end_idx]

                # Delegate dynamically to the configured extraction method
                if args.activation_type == 'eos':
                    get_truth_probe_activations_at_eos(
                        statements=batch_statements,
                        tokenizer=tokenizer,
                        model=model,
                        model_name_arg=args.model_repo_id.split('/')[-1],
                        layers=layer_modules,
                        layer_indices=args.layers,
                        device=args.device,
                        output_dir=args.probe_output_dir,
                        start_index=start_idx,
                        end_index=end_idx,
                        batch_list=len_list,
                        generations_filename=args.generations_file,
                        generations_dir=args.generations_dir
                    )
                elif args.activation_type == '3_pos':
                    get_truth_probe_activations_at_3pos(
                        statements=batch_statements,
                        tokenizer=tokenizer,
                        model=model,
                        model_name_arg=args.model_repo_id.split('/')[-1],
                        layers=layer_modules,
                        layer_indices=args.layers,
                        device=args.device,
                        output_dir=args.probe_output_dir,
                        start_index=start_idx,
                        end_index=end_idx,
                        batch_list=len_list,
                        generations_filename=args.generations_file,
                        generations_dir=args.generations_dir
                    )
                else: 
                    # Default True False Activation Splitting
                    get_truth_probe_activations_at_true_false(
                        statements=batch_statements,
                        tokenizer=tokenizer,
                        model=model,
                        model_name_arg=args.model_repo_id.split('/')[-1],
                        layers=layer_modules,
                        layer_indices=args.layers,
                        device=args.device,
                        output_dir=args.probe_output_dir,
                        start_index=start_idx,
                        end_index=end_idx,
                        batch_list=len_list,
                        generations_filename=args.generations_file,
                        generations_dir=args.generations_dir
                    )

    # SVD STAGE
    if args.stage in ['svd', 'all']:
        if not args.svd_layers:
            parser.error("--svd_layers is required for the 'svd' stage.")
            
        activations_dir = os.path.join(output_dir, 'activations/activations_balanced')
        perform_global_svd(activations_dir, args.svd_dim, args.svd_layers, args.device)

    # TRAIN STAGE
    if args.stage in ['train', 'all']:
        if not args.train_layers:
            parser.error("--train_layers is required for the 'train' stage.")
            
        train_probing_network(args.probe_output_dir, args.train_layers, args.device, args.project)

    if args.stage not in ['generate', 'activate', 'svd', 'train', 'all']:
        print(f"Invalid --stage argument: {args.stage}")