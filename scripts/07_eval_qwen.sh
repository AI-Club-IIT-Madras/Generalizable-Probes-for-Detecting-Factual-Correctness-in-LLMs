#!/bin/bash
# 07_eval_qwen.sh
# Runs eval_pipeline.py for qwen-2.5-3b across all combinations of:
#   probe type  : mlp, logreg, lda, dom  (trained on tf and eos)
#   test dataset: triviaqa (tf + eos), halueval (tf + eos), popqa (tf + eos)
#
# Acts are expected as pre-built unique_only flat .pt files under ACTS_BASE/<split>/
# (either copied from Drive or converted from layerwise .pt by the notebook).
#
# Usage:
#   bash 07_eval_qwen.sh triviaqa
#   bash 07_eval_qwen.sh halueval
#   bash 07_eval_qwen.sh popqa
#   bash 07_eval_qwen.sh all
#   DEVICE=cuda bash 07_eval_qwen.sh all
set -euo pipefail

export PYTHONUNBUFFERED=1

DATASET_GROUP="${1:-all}"   # triviaqa | halueval | popqa | all

# ── Repo / path roots ─────────────────────────────────────────────────────────
REPO_ROOT="${REPO_ROOT:-/content/nonlinear-factual-correctness}"
ACTS_BASE="${ACTS_BASE:-/content/activations/unique_only_acts}"
PROBES_BASE="${PROBES_BASE:-/content/probes}"

MODEL="qwen-2.5-3b"
OUTPUT_DIR="${OUTPUT_DIR:-${REPO_ROOT}/eval_results_qwen}"
mkdir -p "$OUTPUT_DIR"

# ── Device ────────────────────────────────────────────────────────────────────
DEVICE="${DEVICE:-}"
if [[ -z "$DEVICE" ]]; then
    DEVICE=$(python3 -c "import torch; print('cuda' if torch.cuda.is_available() else 'cpu')" 2>/dev/null || echo "cpu")
fi

# Qwen-2.5-3B: 36 layers (0-35)
LAYERS_ALL="$(python3 -c "print(' '.join(map(str, range(0, 36))))")"

# ── Probe directories ─────────────────────────────────────────────────────────
PROBES_TF_MLP="${PROBES_BASE}/true_false_nn_probes/best_models"
PROBES_EOS_MLP="${PROBES_BASE}/eos_probes/best_models"

PROBES_TF_LOGREG="${PROBES_BASE}/qwen-linear/qwen-tf-logreg-probes"
PROBES_TF_LDA="${PROBES_BASE}/qwen-linear/qwen-tf-lda-probes"
PROBES_TF_DOM="${PROBES_BASE}/qwen-linear/qwen-tf-dom-probes"

PROBES_EOS_LOGREG="${PROBES_BASE}/qwen-linear/qwen-eos-logreg-probes"
PROBES_EOS_LDA="${PROBES_BASE}/qwen-linear/qwen-eos-lda-probes"
PROBES_EOS_DOM="${PROBES_BASE}/qwen-linear/qwen-eos-dom-probes"

# ── Test activation directories ───────────────────────────────────────────────
# All splits expected flat in ACTS_BASE/<split>/layer_*_unique_only.pt
ACTS_TRIVIAQA_TF="${ACTS_BASE}/triviaqa_tf"
ACTS_TRIVIAQA_EOS="${ACTS_BASE}/triviaqa_eos"
ACTS_HALUEVAL_TF="${ACTS_BASE}/halueval_tf"
ACTS_HALUEVAL_EOS="${ACTS_BASE}/halueval_eos"
ACTS_POPQA_TF="${ACTS_BASE}/popqa_tf"
ACTS_POPQA_EOS="${ACTS_BASE}/popqa_eos"

# ── Progress tracking ─────────────────────────────────────────────────────────
_TOTAL=0
_DONE=0
_SKIPPED=0
_START_TS=$(date +%s)

_print_progress() {
    local now; now=$(date +%s)
    local elapsed=$(( now - _START_TS ))
    local h=$(( elapsed / 3600 ))
    local m=$(( (elapsed % 3600) / 60 ))
    local s=$(( elapsed % 60 ))
    local elapsed_str
    printf -v elapsed_str "%02d:%02d:%02d" "$h" "$m" "$s"
    local pct=0
    [[ $_TOTAL -gt 0 ]] && pct=$(( (_DONE + _SKIPPED) * 100 / _TOTAL ))
    local bar_len=30
    local filled=$(( pct * bar_len / 100 ))
    local bar=""
    for (( i=0; i<filled; i++ )); do bar+="█"; done
    for (( i=filled; i<bar_len; i++ )); do bar+="░"; done
    printf "\r  ▶ [%s] %3d%%  (%d/%d done, %d skipped)  ⏱ %s  " \
        "$bar" "$pct" "$_DONE" "$_TOTAL" "$_SKIPPED" "$elapsed_str"
}

_section_banner() {
    local title="$1"
    local now; now=$(date +%s)
    local elapsed=$(( now - _START_TS ))
    local h=$(( elapsed / 3600 ))
    local m=$(( (elapsed % 3600) / 60 ))
    local s=$(( elapsed % 60 ))
    echo ""
    echo "╔══════════════════════════════════════════════════════════════╗"
    printf  "║  %-61s║\n" "$title"
    printf  "║  %-61s║\n" "$(printf 'Progress: %d/%d  Elapsed: %02d:%02d:%02d' "$_DONE" "$_TOTAL" "$h" "$m" "$s")"
    echo "╚══════════════════════════════════════════════════════════════╝"
}

# ── Helper: run one eval_pipeline invocation ──────────────────────────────────
# run_eval <dataset> <probe_type> <probe_train> <probe_dir> <acts_dir> <test_pos>
run_eval() {
    local dataset="$1"
    local probe_type="$2"
    local probe_train="$3"
    local probe_dir="$4"
    local acts_dir="$5"
    local test_pos="$6"

    local out_csv="${OUTPUT_DIR}/${MODEL}_${dataset}_train_${probe_train}_${probe_type}_test_${test_pos}.csv"

    (( _TOTAL++ )) || true

    echo ""
    echo "  ┌─ Job $(( _DONE + _SKIPPED + 1 ))/${_TOTAL} ─────────────────────────────────────────────────"
    echo "  │  dataset   : ${dataset}   probe: ${probe_type} [trained:${probe_train}] → test:${test_pos}"
    echo "  │  probe_dir : ${probe_dir}"
    echo "  │  acts_dir  : ${acts_dir}"
    echo "  │  output    : ${out_csv}"
    echo "  └──────────────────────────────────────────────────────────────"

    if [[ ! -d "$acts_dir" ]]; then
        echo "  [SKIP] Acts dir not found: ${acts_dir}"
        (( _SKIPPED++ )) || true
        _print_progress
        echo ""
        return
    fi
    if [[ ! -d "$probe_dir" ]]; then
        echo "  [SKIP] Probe dir not found: ${probe_dir}"
        (( _SKIPPED++ )) || true
        _print_progress
        echo ""
        return
    fi

    # Acts are pre-built unique_only flat files directly in acts_dir.
    # unique_only_save_dir == acts_dir so eval_pipeline finds them immediately.
    # shellcheck disable=SC2086
    python "${REPO_ROOT}/src/eval_pipeline.py" \
        --model       "$MODEL"      \
        --dataset     "$dataset"    \
        --probe_dir   "$probe_dir"  \
        --probe_type  "$probe_type" \
        --probe_train "$probe_train"\
        --acts_dir    "$acts_dir"   \
        --test_pos    "$test_pos"   \
        --output_csv  "$out_csv"    \
        --act_format  "unique_only" \
        --unique_only_save_dir "$acts_dir" \
        --layers      $LAYERS_ALL   \
        --device      "$DEVICE"

    local csv_rows; csv_rows=$(python3 -c "import pandas as pd,sys; df=pd.read_csv('$out_csv'); print(len(df))" 2>/dev/null || echo 0)
    if [[ "$csv_rows" -eq 0 ]]; then
        echo "  ⚠  WARNING: ${out_csv} is EMPTY (0 rows). Check probe/acts compatibility."
    fi

    (( _DONE++ )) || true
    echo "  ✓ Saved → ${out_csv}  (${csv_rows} rows)"
    _print_progress
    echo ""
}

# ── Shortcut: all probe types for one (probe_train, acts_dir, test_pos) ───────
run_all_probe_types() {
    local dataset="$1"
    local probe_train="$2"
    local acts_dir="$3"
    local test_pos="$4"

    if [[ "$probe_train" == "tf" ]]; then
        run_eval "$dataset" mlp    tf "$PROBES_TF_MLP"    "$acts_dir" "$test_pos"
        run_eval "$dataset" logreg tf "$PROBES_TF_LOGREG" "$acts_dir" "$test_pos"
        run_eval "$dataset" lda    tf "$PROBES_TF_LDA"    "$acts_dir" "$test_pos"
        run_eval "$dataset" dom    tf "$PROBES_TF_DOM"    "$acts_dir" "$test_pos"
    else
        run_eval "$dataset" mlp    eos "$PROBES_EOS_MLP"    "$acts_dir" "$test_pos"
        run_eval "$dataset" logreg eos "$PROBES_EOS_LOGREG" "$acts_dir" "$test_pos"
        run_eval "$dataset" lda    eos "$PROBES_EOS_LDA"    "$acts_dir" "$test_pos"
        run_eval "$dataset" dom    eos "$PROBES_EOS_DOM"    "$acts_dir" "$test_pos"
    fi
}

# ════════════════════════════════════════════════════════════════════════════════
# Dataset runners
# ════════════════════════════════════════════════════════════════════════════════
run_triviaqa() {
    _section_banner "TriviaQA / TF acts"
    run_all_probe_types triviaqa tf  "$ACTS_TRIVIAQA_TF" tf   # primary
    run_all_probe_types triviaqa eos "$ACTS_TRIVIAQA_TF" tf   # cross-eval

    _section_banner "TriviaQA / EOS acts"
    run_all_probe_types triviaqa eos "$ACTS_TRIVIAQA_EOS" eos  # primary
    run_all_probe_types triviaqa tf  "$ACTS_TRIVIAQA_EOS" eos  # cross-eval
}

run_halueval() {
    _section_banner "HaluEval / TF acts"
    run_all_probe_types halueval tf  "$ACTS_HALUEVAL_TF" tf
    run_all_probe_types halueval eos "$ACTS_HALUEVAL_TF" tf

    _section_banner "HaluEval / EOS acts"
    run_all_probe_types halueval eos "$ACTS_HALUEVAL_EOS" eos
    run_all_probe_types halueval tf  "$ACTS_HALUEVAL_EOS" eos
}

run_popqa() {
    _section_banner "PopQA / TF acts"
    run_all_probe_types popqa tf  "$ACTS_POPQA_TF" tf
    run_all_probe_types popqa eos "$ACTS_POPQA_TF" tf

    _section_banner "PopQA / EOS acts"
    run_all_probe_types popqa eos "$ACTS_POPQA_EOS" eos
    run_all_probe_types popqa tf  "$ACTS_POPQA_EOS" eos
}

# ════════════════════════════════════════════════════════════════════════════════
# Startup banner + dispatch
# ════════════════════════════════════════════════════════════════════════════════
echo "╔══════════════════════════════════════════════════════════════╗"
echo "║     Qwen-2.5-3B  Evaluation Orchestration                   ║"
echo "╠══════════════════════════════════════════════════════════════╣"
printf "║  %-18s: %-41s║\n" "GROUP"       "$DATASET_GROUP"
printf "║  %-18s: %-41s║\n" "DEVICE"      "$DEVICE"
printf "║  %-18s: %-41s║\n" "REPO_ROOT"   "$REPO_ROOT"
printf "║  %-18s: %-41s║\n" "ACTS_BASE"   "$ACTS_BASE"
printf "║  %-18s: %-41s║\n" "PROBES_BASE" "$PROBES_BASE"
printf "║  %-18s: %-41s║\n" "OUTPUT_DIR"  "$OUTPUT_DIR"
echo "╚══════════════════════════════════════════════════════════════╝"

case "$DATASET_GROUP" in
    triviaqa) run_triviaqa ;;
    halueval) run_halueval ;;
    popqa)    run_popqa    ;;
    all)
        run_triviaqa
        run_halueval
        run_popqa
        ;;
    *)
        echo "Unknown group '${DATASET_GROUP}'. Use: triviaqa | halueval | popqa | all"
        exit 1
        ;;
esac

# ── Final summary ─────────────────────────────────────────────────────────────
END_TS=$(date +%s)
ELAPSED=$(( END_TS - _START_TS ))
H=$(( ELAPSED / 3600 )); M=$(( (ELAPSED % 3600) / 60 )); S=$(( ELAPSED % 60 ))

echo ""
echo "╔══════════════════════════════════════════════════════════════╗"
echo "║     All evaluation runs complete                             ║"
printf "║  %-18s: %-41s║\n" "Completed"   "$(( _DONE )) jobs"
printf "║  %-18s: %-41s║\n" "Skipped"     "$(( _SKIPPED )) jobs"
printf "║  %-18s: %-41s║\n" "Wall time"   "$(printf '%02d:%02d:%02d' $H $M $S)"
printf "║  %-18s: %-41s║\n" "Results in"  "$OUTPUT_DIR/"
echo "╚══════════════════════════════════════════════════════════════╝"
