# Generalizable Probes for Detecting Factual Correctness in LLMs

Code for the paper *Generalizable Probes for Detecting Factual Correctness in LLMs* (arXiv link: https://arxiv.org/abs/2611.39659).

We train probes on residual-stream activations of three instruction-tuned LLMs (Gemma-2-2b-it, Llama-3.2-3B-Instruct, Qwen2.5-3B-Instruct) to detect whether the model's own answers are factually correct. A balanced four-class labelling scheme appends "True" or "False" to each generated answer, so features of the answer alone cannot predict the label. Probes are trained on TriviaQA and tested without retraining on HaluEval and PopQA. We compare a small MLP probe with logistic regression, difference-of-means and LDA (fitted on the full training set, with and without covariance shrinkage), and study SVD-projected probes on Gemma-2-2b-it.

Model generations and all evaluation results are available at:
https://drive.google.com/drive/folders/1MYy4VNIONU0sUAcNAtM1c9rHKxohs0Fh

## Setup

```bash
python -m venv venv
source venv/bin/activate
pip install -r requirements.txt
```

Gated models (Gemma, Llama) need a Hugging Face token. Set it as an environment variable; it is never stored in the code:

```bash
export HF_TOKEN=...
```

## Repository structure

```
data/raw_datasets/   TriviaQA (20K train / 2K validation / 2K test queries), HaluEval and PopQA questions
src/                 Core pipeline
  generate_and_activate.py   sampling 32 answers per query and extracting activations (T/F and EOS positions)
  balancing_true_false.py,   building the balanced four-class (CT/CF/WT/WF) training and validation sets
  balancing_3_pos.py
  combine_acts.py            unique-only test sets (first correct and first incorrect answer per query)
  train.py, model.py         MLP probe (d -> 256 -> 64 -> 32 -> 1, LeakyReLU)
  train_linear_probes.py     logistic regression, difference-of-means and LDA
  eval_pipeline.py           test evaluation with 1,000-permutation significance tests
  perform_svd.py             SVD projections
  shap_pipeline.py           SHAP attribution
  complete_pipeline.py       entry point that routes to each stage
scripts/             Shell scripts for each stage (01_generate ... 07_eval)
parallel probes/     Optuna sweep over learning rate and batch size for the MLP probes
notebooks/           Colab notebooks for the experiments reported in the paper
  shrinkage_lda_full_data.ipynb       full-data LDA, Ledoit-Wolf and validation-tuned shrinkage
  train_svd_probes_gemma_tf.ipynb     SVD-projected probes (Gemma-2-2b-it)
  eval_gemma_svd_std_triviaqa_tf.ipynb  evaluation of the SVD probes on TriviaQA, HaluEval and PopQA
  val_scores_all_probes.ipynb         validation AUROC per layer, used for layer selection
  eval_*.ipynb                        test evaluation of MLP and linear probes
  shap_analysis_colab.ipynb           SHAP analysis
```

## Pipeline

1. **Generate** answers (32 samples per query, T = 0.7, top-p = 0.9): `scripts/01_generate.sh`
2. **Extract activations** at the T/F evaluation token and at the end-of-sequence token: `scripts/02_activate.sh`
3. **SVD** projections (optional, for the subspace analysis): `scripts/03_svd.sh`
4. **Train** MLP probes: `scripts/04_train.sh`; linear probes: `scripts/05_train_linear.sh`
5. **SHAP** attribution: `scripts/06_shap.sh`
6. **Evaluate** on the unique-only test sets: `scripts/07_eval.sh` (Gemma), `scripts/07_eval_llama.sh`, `scripts/07_eval_qwen.sh`

Paths in the scripts and notebooks point to our Colab/Google Drive layout; adjust them to your own storage.

Layers are selected using TriviaQA validation data only, and the same layer is used for every test set.

## Datasets

TriviaQA (Joshi et al., 2017), HaluEval (Li et al., 2023) and PopQA (Mallen et al., 2023) are publicly available; the copies in `data/raw_datasets/` are the query splits used in the paper. For HaluEval only the question is used, without the knowledge passage.
