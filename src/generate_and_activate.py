import json
import os
import torch
from thefuzz import fuzz
from tqdm import tqdm
from transformer_lens import HookedTransformer

from utils import create_prompts, generate_model_answers


class Hook:
    """Hook class compatible with both PyTorch forward hooks and TransformerLens HookPoints."""
    def __init__(self):
        self.out = None

    def __call__(self, *args, **kwargs):
        # TransformerLens signature: (value, hook)
        if len(args) == 2:
            value, hook = args
            self.out = value.detach().cpu()
            return value

        # PyTorch forward-hook signature: (module, module_inputs, module_outputs)
        elif len(args) == 3:
            module, module_inputs, module_outputs = args
            out = module_outputs[0] if isinstance(module_outputs, tuple) else module_outputs
            self.out = out.detach().cpu()
            return

        else:
            raise ValueError(
                "Hook called with unexpected signature. Expected "
                "(value, hook) or (module, inputs, outputs)."
            )


def _get_suffix_ids(tokenizer, suffix_text: str) -> list[int]:
    return tokenizer(suffix_text, add_special_tokens=False)["input_ids"]


def _build_padded_batch(
    all_ids: list[list[int]],
    pad_id: int,
    device: torch.device | str,
) -> tuple[torch.Tensor, torch.Tensor, list[int]]:
    """
    Right-pad a list of token-id sequences to uniform length.

    Returns
    -------
    input_ids      : LongTensor [B, T]
    attention_mask : LongTensor [B, T]  (1 = real token, 0 = pad)
    real_lengths   : list[int]          (number of real tokens per row)
    """
    max_len = max(len(ids) for ids in all_ids)
    padded, masks, real_lengths = [], [], []

    for ids in all_ids:
        real_len = len(ids)
        pad_len = max_len - real_len
        padded.append(ids + [pad_id] * pad_len)
        masks.append([1] * real_len + [0] * pad_len)
        real_lengths.append(real_len)

    input_ids = torch.tensor(padded, dtype=torch.long, device=device)
    attention_mask = torch.tensor(masks, dtype=torch.long, device=device)
    return input_ids, attention_mask, real_lengths


def _last_real_token_acts(
    resid: torch.Tensor,           # [B, T, D]  — already on CPU
    attention_mask: torch.Tensor,  # [B, T]     — on any device
) -> torch.Tensor:
    """
    For each sample in the batch, gather the activation at the last real token
    (the final non-pad position under right-padding).
    """
    last_idx = attention_mask.sum(dim=1) - 1
    last_idx = last_idx.cpu()
    b = resid.shape[0]
    return resid[torch.arange(b), last_idx, :]


def generate_and_label_answers(
    statements,
    correct_answers,
    tokenizer,
    model,
    device,
    num_generations=32,
    output_dir="current_run",
    temperature=0.7,
    top_p=0.9,
    max_new_tokens=64
):
    """
    Generate answers for a slice of statements in batch,
    label them for correctness, and save/update the results in a central JSON cache.

    Args:
        statements (list of str): List of input queries or statements.
        correct_answers (list of str/list): Ground-truth answers.
        tokenizer: Tokenizer associated with the model.
        model: Loaded model used for generation.
        device (str): Device to run generation on.
        num_generations (int): Number of answers to generate per statement.
        output_dir (str): Root directory where generated cache will be stored.
        temperature (float): Sampling temperature.
        top_p (float): Nucleus sampling probability.
        max_new_tokens (int): Maximum generated response length.
    """
    model_name = model.name_or_path.replace("/", "_") if hasattr(model, "name_or_path") else "unknown"

    generations_dir = os.path.join(output_dir, "generations")
    os.makedirs(generations_dir, exist_ok=True)
    generations_cache_path = os.path.join(generations_dir, f"{model_name}_generations.json")

    if os.path.exists(generations_cache_path):
        with open(generations_cache_path, "r", encoding="utf-8") as f:
            generations_cache = json.load(f)
    else:
        generations_cache = {}

    batch_statements = []
    batch_correct_answers = []
    for stmt, correct_ans in zip(statements, correct_answers):
        if stmt not in generations_cache:
            batch_statements.append(stmt)
            batch_correct_answers.append(correct_ans)

    if not batch_statements:
        return

    prompts = create_prompts(batch_statements, model_name)

    print(f"Generating using temperature {temperature} and top_p = {top_p}")

    all_generated, _ = generate_model_answers(
        prompts,
        model,
        tokenizer,
        device,
        model_name,
        max_tokens=max_new_tokens,
        num_return_sequences=num_generations,
        do_sample=True,
        top_p=0.9,
        temperature=0.7,
        use_transformer_lens=False
    )

    for i, stmt in enumerate(batch_statements):
        stmt_generations = all_generated[i * num_generations:(i + 1) * num_generations]
        generated_texts = [g.strip() for g in stmt_generations]

        try:
            correct_answers_list = eval(batch_correct_answers[i])
            if not isinstance(correct_answers_list, list):
                correct_answers_list = [str(correct_answers_list)]
        except (SyntaxError, NameError):
            correct_answers_list = [str(batch_correct_answers[i])]

        ground_truth_labels = []
        for text in generated_texts:
            is_match = any(
                fuzz.partial_ratio(str(ans).lower(), text.lower()) > 90
                for ans in correct_answers_list
            )
            ground_truth_labels.append(1 if is_match else 0)

        generations_cache[stmt] = {
            "prompt": prompts[i],
            "generated_answers": generated_texts,
            "ground_truth_labels": ground_truth_labels
        }

    with open(generations_cache_path, "w", encoding="utf-8") as f:
        json.dump(generations_cache, f, indent=2, ensure_ascii=False)

    print(f"\nGeneration and labeling complete for this slice. Cache updated at '{generations_cache_path}'.")


def get_truth_probe_activations_at_true_false(
    statements,
    tokenizer,
    model,
    model_name_arg,
    layers,
    layer_indices,
    device,
    batch_list,
    output_dir="current_run",
    start_index=0,
    end_index=0,
    generations_filename="generated_completions_20k.json",
    generations_dir="generations"
):
    """
    Extract and save final-token residual activations for generated answers after
    appending "True" and "False" to each generation.
    """
    model_name = model_name_arg
    generations_dir = os.path.join(output_dir, "generations")
    activations_dir = os.path.join(output_dir, "activations", model_name)
    os.makedirs(activations_dir, exist_ok=True)
    generations_cache_path = os.path.join(generations_dir, generations_filename)

    if not os.path.exists(generations_cache_path):
        raise FileNotFoundError(
            f"Generations cache not found at {generations_cache_path}. "
            "Please run the 'generate' stage first."
        )

    with open(generations_cache_path, "r", encoding="utf-8") as f:
        generations_cache = json.load(f)

    if -1 in layer_indices:
        layer_indices = list(range(len(layers)))

    pad_id = tokenizer.pad_token_id
    if pad_id is None:
        raise ValueError(
            "Tokenizer does not have a pad_token_id defined, which is required for batching."
        )

    true_suffix_ids = _get_suffix_ids(tokenizer, " True")
    false_suffix_ids = _get_suffix_ids(tokenizer, " False")
    assert true_suffix_ids and false_suffix_ids, (
        "Tokenizer returned empty ids for ' True' or ' False'"
    )

    for local_idx, stmt in enumerate(tqdm(
        statements,
        desc="Stage : Extracting Activations",
        total=len(statements)
    )):
        global_stmt_idx = start_index + local_idx

        if global_stmt_idx == 334:
            print("Skipping sample 334 due to known OOM issue.")
            continue

        if stmt not in generations_cache:
            print(f"Warning: Statement (Index {global_stmt_idx}) '{stmt[:50]}...' not found in cache. Skipping.")
            continue

        output_exists = all(
            os.path.exists(os.path.join(activations_dir, f"layer_{l_idx}_stmt_{global_stmt_idx}.pt"))
            for l_idx in layer_indices
        )
        if output_exists:
            continue

        generation_data = generations_cache[stmt]
        final_labels = []
        base_prompt = generation_data["prompt"]
        all_ids_batch: list[list[int]] = []

        for answer_text, ground_truth in zip(
            generation_data["generated_answers"],
            generation_data["ground_truth_labels"]
        ):
            body_text = f"{base_prompt} {answer_text}"
            body_ids = tokenizer(body_text, add_special_tokens=False)["input_ids"]

            all_ids_batch.append(body_ids + true_suffix_ids)
            all_ids_batch.append(body_ids + false_suffix_ids)
            final_labels.append(ground_truth)
            final_labels.append(1 - ground_truth)

        batch_size = 16
        all_last_token_resid = [[] for _ in range(model.cfg.n_layers)]

        for i in range(0, len(all_ids_batch), batch_size):
            batch_ids = all_ids_batch[i:i + batch_size]
            input_ids, attn_mask, _ = _build_padded_batch(batch_ids, pad_id, device)

            with torch.no_grad():
                _, cache = model.run_with_cache(input_ids)

            attn_mask_cpu = attn_mask.cpu()

            for l_idx in range(model.cfg.n_layers):
                resid = cache[f"blocks.{l_idx}.hook_resid_post"].cpu()
                last_acts = _last_real_token_acts(resid, attn_mask_cpu)
                all_last_token_resid[l_idx].append(last_acts)

            del cache, input_ids, attn_mask, attn_mask_cpu, resid
            torch.cuda.empty_cache()

        last_token_resid = [
            torch.cat(all_last_token_resid[l_idx], dim=0)
            for l_idx in range(model.cfg.n_layers)
        ]

        batch_slice = batch_list[global_stmt_idx]
        offset = 0
        num_rows = batch_slice * 2
        stmt_labels = final_labels[offset:offset + num_rows]

        for l_idx in range(model.cfg.n_layers):
            q_acts = last_token_resid[l_idx][offset:offset + num_rows, :]

            data = {
                "activations": q_acts.cpu(),
                "labels": torch.tensor(stmt_labels)
            }
            save_path = os.path.join(activations_dir, f"layer_{l_idx}_stmt_{global_stmt_idx}.pt")
            torch.save(data, save_path)

    torch.cuda.empty_cache()
    print(f"\nActivation extraction complete for this slice. Activations saved in '{activations_dir}'.")


def get_truth_probe_activations_at_eos(
    statements,
    tokenizer,
    model,
    model_name_arg,
    layers,
    layer_indices,
    device,
    batch_list,
    output_dir="current_run",
    start_index=0,
    end_index=0,
    generations_filename=None,
    generations_dir=None
):
    """
    Extract and save final-token residual activations for generated answers
    after appending the model EOS token.
    """
    model_name = model_name_arg
    activations_dir = os.path.join(output_dir, "activations", model_name)
    os.makedirs(activations_dir, exist_ok=True)

    if not generations_dir or not generations_filename:
        raise ValueError("generations_dir and generations_filename must be provided for EOS extraction.")

    generations_cache_path = os.path.join(generations_dir, generations_filename)

    if not os.path.exists(generations_cache_path):
        raise FileNotFoundError(
            f"Generations cache not found at {generations_cache_path}. "
            "Please run the 'generate' stage first."
        )

    with open(generations_cache_path, "r", encoding="utf-8") as f:
        generations_cache = json.load(f)

    if -1 in layer_indices:
        layer_indices = list(range(len(layers)))

    pad_id = tokenizer.pad_token_id
    if pad_id is None:
        raise ValueError(
            "Tokenizer does not have a pad_token_id defined, which is required for batching."
        )

    eos_token_str = tokenizer.eos_token if hasattr(tokenizer, "eos_token") and tokenizer.eos_token else "<eos>"
    eos_suffix_ids = _get_suffix_ids(tokenizer, eos_token_str)
    assert eos_suffix_ids, f"Tokenizer returned empty ids for EOS token '{eos_token_str}'"

    for local_idx, stmt in enumerate(tqdm(
        statements,
        desc="Stage : Extracting Activations (<EOS> token)",
        total=len(statements)
    )):
        global_stmt_idx = start_index + local_idx

        if global_stmt_idx == 334:
            print("Skipping sample 334 due to known OOM issue.")
            continue

        if stmt not in generations_cache:
            print(f"Warning: Statement (Index {global_stmt_idx}) '{stmt[:50]}...' not found in cache. Skipping.")
            continue

        output_exists = all(
            os.path.exists(os.path.join(activations_dir, f"layer_{l_idx}_stmt_{global_stmt_idx}.pt"))
            for l_idx in layer_indices
        )
        if output_exists:
            continue

        generation_data = generations_cache[stmt]
        final_labels = []
        all_ids_batch: list[list[int]] = []
        base_prompt = generation_data["prompt"]

        for answer_text, ground_truth in zip(
            generation_data["generated_answers"],
            generation_data["ground_truth_labels"]
        ):
            body_text = f"{base_prompt} {answer_text}"
            body_ids = tokenizer(body_text, add_special_tokens=False)["input_ids"]
            all_ids_batch.append(body_ids + eos_suffix_ids)
            final_labels.append(ground_truth)

        batch_size = 8
        all_last_token_resid = [[] for _ in range(model.cfg.n_layers)]

        for i in range(0, len(all_ids_batch), batch_size):
            batch_ids = all_ids_batch[i:i + batch_size]
            input_ids, attn_mask, _ = _build_padded_batch(batch_ids, pad_id, device)

            with torch.no_grad():
                _, cache = model.run_with_cache(input_ids)

            attn_mask_cpu = attn_mask.cpu()

            for l_idx in range(model.cfg.n_layers):
                resid = cache[f"blocks.{l_idx}.hook_resid_post"].cpu()
                last_acts = _last_real_token_acts(resid, attn_mask_cpu)
                all_last_token_resid[l_idx].append(last_acts)

            del cache, input_ids, attn_mask, attn_mask_cpu, resid
            torch.cuda.empty_cache()

        last_token_resid = [
            torch.cat(all_last_token_resid[l_idx], dim=0)
            for l_idx in range(model.cfg.n_layers)
        ]

        batch_slice = batch_list[global_stmt_idx]
        offset = 0
        num_rows = batch_slice
        stmt_labels = final_labels[offset:offset + num_rows]

        for l_idx in range(model.cfg.n_layers):
            q_acts = last_token_resid[l_idx][offset:offset + num_rows, :]

            data = {
                "activations": q_acts.cpu(),
                "labels": torch.tensor(stmt_labels)
            }
            save_path = os.path.join(activations_dir, f"layer_{l_idx}_stmt_{global_stmt_idx}.pt")
            torch.save(data, save_path)

    torch.cuda.empty_cache()
    print(f"\nActivation extraction complete for this slice. Activations saved in '{activations_dir}'.")


def get_truth_probe_activations_at_3pos(
    statements,
    tokenizer,
    model,
    model_name_arg,
    layers,
    layer_indices,
    device,
    batch_list,
    output_dir="current_run",
    start_index=0,
    end_index=0,
    generations_filename=None,
    generations_dir=None
):
    """
    Extract and save residual activations for generated answers at three positions:
      1. eos       -> final real token of the full sequence
      2. last_gen  -> last token of the generated answer
      3. last_q    -> last token of the base prompt/question
    """
    model_name = model_name_arg
    base_activations_dir = os.path.join(output_dir, "activations", model_name)

    pos_dirs = {
        "eos": os.path.join(base_activations_dir, "eos"),
        "last_gen": os.path.join(base_activations_dir, "last_gen"),
        "last_q": os.path.join(base_activations_dir, "last_q"),
    }
    for d in pos_dirs.values():
        os.makedirs(d, exist_ok=True)

    if not generations_dir or not generations_filename:
        raise ValueError("generations_dir and generations_filename must be provided.")

    generations_cache_path = os.path.join(generations_dir, generations_filename)
    if not os.path.exists(generations_cache_path):
        raise FileNotFoundError(
            f"Generations cache not found at {generations_cache_path}. "
            "Please run the generation stage first."
        )

    with open(generations_cache_path, "r", encoding="utf-8") as f:
        generations_cache = json.load(f)

    if -1 in layer_indices:
        layer_indices = list(range(model.cfg.n_layers))

    pad_id = tokenizer.pad_token_id
    if pad_id is None:
        raise ValueError(
            "Tokenizer does not have a pad_token_id defined, which is required for batching."
        )

    eos_token_str = tokenizer.eos_token if hasattr(tokenizer, "eos_token") and tokenizer.eos_token else "<eos>"
    eos_suffix_ids = _get_suffix_ids(tokenizer, eos_token_str)
    assert eos_suffix_ids, f"Tokenizer returned empty ids for EOS token '{eos_token_str}'"

    for local_idx, stmt in enumerate(tqdm(
        statements,
        desc="Stage: Extracting Activations (3 positions)",
        total=len(statements)
    )):
        global_stmt_idx = start_index + local_idx

        if global_stmt_idx == 334:
            print("Skipping sample 334 due to known OOM issue.")
            continue

        if stmt not in generations_cache:
            print(
                f"Warning: Statement (Index {global_stmt_idx}) "
                f"'{stmt[:50]}...' not found in cache. Skipping."
            )
            continue

        output_exists = all(
            os.path.exists(os.path.join(
                pos_dirs[pos], f"layer_{l_idx}_stmt_{global_stmt_idx}.pt"
            ))
            for pos in pos_dirs
            for l_idx in layer_indices
        )
        if output_exists:
            continue

        generation_data = generations_cache[stmt]
        base_prompt = generation_data["prompt"]
        answer_texts = generation_data["generated_answers"]
        ground_truths = generation_data["ground_truth_labels"]

        base_ids_len = len(
            tokenizer(base_prompt, add_special_tokens=False)["input_ids"]
        )

        all_ids_batch: list[list[int]] = []
        final_labels: list[int] = []
        last_q_indices: list[int] = []
        last_gen_indices: list[int] = []

        for answer_text, ground_truth in zip(answer_texts, ground_truths):
            body_text = f"{base_prompt} {answer_text}"
            body_ids = tokenizer(body_text, add_special_tokens=False)["input_ids"]

            body_ids_trunc = body_ids
            full_ids = body_ids_trunc + eos_suffix_ids

            all_ids_batch.append(full_ids)
            final_labels.append(ground_truth)

            lq_idx = min(base_ids_len - 1, len(body_ids_trunc) - 1)
            last_q_indices.append(lq_idx)

            lg_idx = len(body_ids_trunc) - 1
            last_gen_indices.append(lg_idx)

        batch_size = 8
        all_acts = {pos: [[] for _ in range(model.cfg.n_layers)] for pos in pos_dirs}

        for i in range(0, len(all_ids_batch), batch_size):
            batch_ids = all_ids_batch[i:i + batch_size]
            batch_lq = last_q_indices[i:i + batch_size]
            batch_lg = last_gen_indices[i:i + batch_size]

            input_ids, attention_mask, real_lengths = _build_padded_batch(
                batch_ids, pad_id, device
            )

            batch_lq = [
                min(idx, real_lengths[b] - 1) for b, idx in enumerate(batch_lq)
            ]
            batch_lg = [
                min(idx, real_lengths[b] - 1) for b, idx in enumerate(batch_lg)
            ]
            batch_eos = [rl - 1 for rl in real_lengths]

            with torch.no_grad():
                _, cache = model.run_with_cache(
                    input_ids,
                    attention_mask=attention_mask,
                )

            B = len(batch_ids)
            for l_idx in range(model.cfg.n_layers):
                resid = cache[f"blocks.{l_idx}.hook_resid_post"].cpu()

                eos_acts = resid[torch.arange(B), torch.tensor(batch_eos), :].cpu()
                last_gen_acts = resid[torch.arange(B), torch.tensor(batch_lg), :].cpu()
                last_q_acts = resid[torch.arange(B), torch.tensor(batch_lq), :].cpu()

                all_acts["eos"][l_idx].append(eos_acts)
                all_acts["last_gen"][l_idx].append(last_gen_acts)
                all_acts["last_q"][l_idx].append(last_q_acts)

            del cache, input_ids, attention_mask, resid
            torch.cuda.empty_cache()

        concat_acts = {
            pos: [
                torch.cat(all_acts[pos][l_idx], dim=0)
                for l_idx in range(model.cfg.n_layers)
            ]
            for pos in pos_dirs
        }

        batch_slice = batch_list[global_stmt_idx]
        num_rows = batch_slice
        stmt_labels = torch.tensor(final_labels[:num_rows])

        for pos, acts_per_layer in concat_acts.items():
            for l_idx in range(model.cfg.n_layers):
                data = {
                    "activations": acts_per_layer[l_idx][:num_rows, :],
                    "labels": stmt_labels,
                }
                save_path = os.path.join(
                    pos_dirs[pos], f"layer_{l_idx}_stmt_{global_stmt_idx}.pt"
                )
                torch.save(data, save_path)

    torch.cuda.empty_cache()
    print(
        f"\nActivation extraction complete.\n"
        f"  EOS activations           → {pos_dirs['eos']}\n"
        f"  Last-gen activations      → {pos_dirs['last_gen']}\n"
        f"  Last-question activations → {pos_dirs['last_q']}"
    )