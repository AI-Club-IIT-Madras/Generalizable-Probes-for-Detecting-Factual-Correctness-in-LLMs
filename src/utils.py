import os
import glob
from tqdm import tqdm
import pandas as pd
import torch as t
from torch.utils.data import TensorDataset
from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer
from huggingface_hub import login

def load_model(model_repo_id: str, device: str, use_transformer_lens=False):

    hf_token = os.environ.get("HF_TOKEN")
    if hf_token:
        login(token=hf_token)

    if use_transformer_lens:
        # Imported lazily: transformer_lens (and its transformers/torchvision
        # version requirements) is only needed for this optional code path,
        # not for plain HF model loading or pure activation/probe evaluation.
        from transformer_lens import HookedTransformer
        print(f"Loading TransformerLens model: {model_repo_id}")
        model = HookedTransformer.from_pretrained(model_repo_id)
        tokenizer = model.tokenizer
        layers = model.blocks
    else:
        print(f"Loading HuggingFace model: {model_repo_id}")

        model = AutoModelForCausalLM.from_pretrained(
            model_repo_id,
            device_map = 'auto',
            torch_dtype=t.bfloat16 if (t.cuda.is_available() and t.cuda.is_bf16_supported()) else t.float16)

        tokenizer = AutoTokenizer.from_pretrained(model_repo_id)

        if tokenizer.pad_token is None:
            tokenizer.pad_token = tokenizer.eos_token
            model.config.pad_token_id = model.config.eos_token_id

        layers = getattr(getattr(model, "model", None), "layers", None)
        if layers is None:
            raise AttributeError(f"Could not find layers for model {model_repo_id}.")

    return tokenizer, model, layers


def load_statements(dataset_name):
    df = pd.read_csv(dataset_name, encoding="utf-8")
    question_col = "statement" if "statement" in df.columns else "raw_question"
    label_col = "label" if "label" in df.columns else "correct_answer"

    if question_col not in df.columns or label_col not in df.columns:
        raise ValueError("Dataset must have a question column and an answer column.")

    return df, df[question_col].tolist(), df[label_col].tolist()


def load_activations(activations_dir, layer_idx, device, project=False):
    """
    Load activations for one layer and optionally project them with a saved SVD matrix.

    Expects files named ``layer_{layer_idx}_*.pt`` containing ``activations`` and
    ``labels``. Returns a ``TensorDataset`` with activations and labels.
    """
    print("loading activations")

    if not os.path.isdir(activations_dir):
        raise FileNotFoundError(f"Activation directory not found: {activations_dir}")

    file_pattern = os.path.join(activations_dir, f"layer_{layer_idx}_*.pt")
    matching_files = sorted(glob.glob(file_pattern))
    if not matching_files:
        raise FileNotFoundError(
            f"No activation files found for layer {layer_idx} in {activations_dir}"
        )

    projection_matrix = None
    if project:
        svd_dir = os.path.join(os.path.dirname(activations_dir), "svd_components")
        projection_matrix_path = os.path.join(
            svd_dir, f"projection_matrix_layer_{layer_idx}.pt"
        )
        if not os.path.exists(projection_matrix_path):
            raise FileNotFoundError(
                f"Projection matrix not found for layer {layer_idx}: {projection_matrix_path}"
            )
        projection_matrix = t.load(projection_matrix_path).to(device)

    activations_list = []
    labels_list = []
    expected_feature_dim = None

    for fname in tqdm(matching_files, desc=f"Loading L{layer_idx}", leave=False):
        data = t.load(fname)

        if "activations" not in data or "labels" not in data:
            raise KeyError(f"File {fname} must contain 'activations' and 'labels'")

        activations = data["activations"]
        labels = data["labels"]

        if not isinstance(activations, t.Tensor):
            try:
                activations = t.stack(activations)
            except Exception:
                activations = t.tensor(activations)

        labels = t.tensor(labels)

        if activations.ndim != 2:
            raise ValueError(
                f"Activations in {fname} must have shape (num_samples, d_model)"
            )

        if labels.shape[0] != activations.shape[0]:
            raise ValueError(
                f"Label count does not match activation count in {fname}"
            )

        if expected_feature_dim is None:
            expected_feature_dim = activations.shape[1]
        elif activations.shape[1] != expected_feature_dim:
            raise ValueError(
                f"Inconsistent activation width in {fname}: expected {expected_feature_dim}, got {activations.shape[1]}"
            )

        activations = activations.to(device)

        if project:
            if projection_matrix.shape[1] != activations.shape[1]:
                raise ValueError(
                    f"Projection matrix shape {tuple(projection_matrix.shape)} does not match activations shape {tuple(activations.shape)}"
                )
            if activations.dtype != projection_matrix.dtype:
                activations = activations.to(projection_matrix.dtype)
            activations = (projection_matrix @ activations.T).T

        activations_list.append(activations)
        labels_list.append(labels)

    return TensorDataset(
        t.cat(activations_list, dim=0),
        t.cat(labels_list, dim=0).float().unsqueeze(1),
    )


def load_preprojected_dataset(projected_dir, layer_idx):
    """
    Load a preprojected activation file for one layer and return a TensorDataset.
    """
    if not os.path.isdir(projected_dir):
        raise FileNotFoundError(f"Projected directory not found: {projected_dir}")

    fname = os.path.join(projected_dir, f"layer_{layer_idx}_balanced.pt")
    if not os.path.exists(fname):
        raise FileNotFoundError(
            f"Preprojected file not found for layer {layer_idx}: {fname}"
        )

    data = t.load(fname, weights_only=False)

    if "activations" not in data or "labels" not in data:
        raise KeyError(f"File {fname} must contain 'activations' and 'labels'")

    activations = data["activations"]
    labels = data["labels"]

    if not isinstance(activations, t.Tensor):
        try:
            activations = t.stack(activations)
        except Exception:
            activations = t.tensor(activations)

    labels = t.tensor(labels)

    if activations.ndim != 2:
        raise ValueError(
            f"Activations in {fname} must have shape (num_samples, feature_dim)"
        )

    if labels.shape[0] != activations.shape[0]:
        raise ValueError(f"Label count does not match activation count in {fname}")

    return TensorDataset(activations, labels.float().unsqueeze(1))

def create_prompts(statements, model_name):
    """Applies the correct prompt format based on the model type."""
    model_name = model_name.lower()
    if 'gemma' in model_name:
        return [f"<start_of_turn>user\n{s}<end_of_turn>\n<start_of_turn>model\n" for s in statements]
    elif 'llama' in model_name:
        return [f"<|begin_of_text|><|start_header_id|>user<|end_header_id|>\n{s}<|eot_id|>\n<|start_header_id|>assistant<|end_header_id|>\n" for s in statements]
    elif 'qwen' in model_name:
        return [f"<|im_start|>user\n{s} <|im_end|>\n<|im_start|>assistant\n" for s in statements]
    else:
        return statements

def generate_model_answers(
    prompts,
    model,
    tokenizer,
    device,
    model_name,
    max_tokens=2,
    stopping_criteria=None,
    num_return_sequences=1,
    temperature = 0.7,
    top_p = 0.9,
    do_sample = True,
    additional_kwargs = None,
    use_transformer_lens = False
    ):
    import torch as t

    if tokenizer.pad_token is None:
        if tokenizer.eos_token is not None:
            tokenizer.pad_token = tokenizer.eos_token
        else:
            tokenizer.add_special_tokens({'pad_token': '<pad>'})
            model.resize_token_embeddings(len(tokenizer))

    model = model.to(device)

    # Tokenize all prompts at once
    inputs = tokenizer(prompts, return_tensors="pt", padding=True, truncation=True).to(device)
    tokens = inputs["input_ids"].to(device)

    # Generate in batch
    print(max_tokens, " : Max tokens at utils.py, generate_model_answers")
    if use_transformer_lens:
        with t.no_grad():
            generated = model.generate(
                tokens,
                max_new_tokens=max_tokens,
                temperature=temperature,
                top_k=None,
                top_p=top_p,
                do_sample=do_sample
            )
    else: 
        with t.no_grad():
            generated = model.generate(
                tokens,
                max_new_tokens = max_tokens,
                temperature=temperature,
                num_return_sequences = num_return_sequences,
                top_k = None,
                top_p = top_p,
                do_sample=do_sample
            )

    # Decode outputs
    all_model_answers_raw = []
    all_generated_ids = []

    batch_size = len(prompts)
    for i in range(batch_size * num_return_sequences):
        prompt_idx = i // num_return_sequences
        input_len = inputs['input_ids'][prompt_idx].shape[0]
        generated_ids = generated[i][input_len:]
        if use_transformer_lens:
            model_answer_raw = model.to_string(generated_ids)
        else:
            model_answer_raw = tokenizer.decode(generated_ids, skip_special_tokens=True)
        all_model_answers_raw.append(model_answer_raw)
        all_generated_ids.append(generated_ids.cpu())

    return all_model_answers_raw, all_generated_ids