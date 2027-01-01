#!/usr/bin/env bash
# Reproduce the two-stage AgentVulDetector training pipeline.
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$ROOT_DIR"

PYTHON_BIN="${PYTHON_BIN:-python}"
DATA_PATH="${DATA_PATH:-data/reposvul.jsonl}"
RUN_NAME="${RUN_NAME:-reposvul}"
SEED="${SEED:-20260715}"
GPU_ID="${GPU_ID:-0}"
STAGE1_EPOCHS="${STAGE1_EPOCHS:-5}"
STAGE2_EPOCHS="${STAGE2_EPOCHS:-5}"
BATCH_SIZE="${BATCH_SIZE:-16}"
ENCODER_LR="${ENCODER_LR:-2e-5}"
HEAD_LR="${HEAD_LR:-1e-4}"
CLASS_WEIGHT_MULTIPLIER="${CLASS_WEIGHT_MULTIPLIER:-1.0}"
LAMBDA_CF="${LAMBDA_CF:-0.2}"
CF_MARGIN="${CF_MARGIN:-0.5}"
TOP_K="${TOP_K:-2}"
EVIDENCE_INPUT="${EVIDENCE_INPUT:-data/ReposVul.jsonl}"
EVIDENCE_OUTPUT="${EVIDENCE_OUTPUT:-$DATA_PATH}"
EVIDENCE_WORK_DIR="${EVIDENCE_WORK_DIR:-experiments/openclaw_evidence}"
OPENCLAW_MODEL="${OPENCLAW_MODEL:-openai/gpt-5.4}"
EVIDENCE_SPLIT_SEED="${EVIDENCE_SPLIT_SEED:-42}"
EVIDENCE_SPLIT_STRATEGY="${EVIDENCE_SPLIT_STRATEGY:-project}"

ROLE_MODE="${ROLE_MODE:-jev}"
JEV_MODEL="${JEV_MODEL:-jev-latest}"
JEV_WORKERS="${JEV_WORKERS:-4}"
JEV_CACHE_ONLY="${JEV_CACHE_ONLY:-0}"
case "$ROLE_MODE" in
  jev|learned) ;;
  *) echo "Invalid ROLE_MODE: $ROLE_MODE (expected jev or learned)" >&2; exit 2 ;;
esac
INPUT_ARGS=(--role-mode "$ROLE_MODE")
if [[ "$ROLE_MODE" == jev ]]; then
  INPUT_ARGS+=(--roles "${ROLES_PATH:-$(dirname "$DATA_PATH")/roles.json}")
fi

export CUDA_VISIBLE_DEVICES="$GPU_ID"

usage() {
  cat <<'EOF'
Usage: ./entry.sh <train|stage1|stage2|evidence|roles> [options]

Commands:
  train                 Run Stage I followed by Stage II (default).
  stage1                Run only Stage I.
  stage2                Run only Stage II using the validation-best Stage I epoch.
  roles                 Generate or resume single-evidence Jev decisions for DATA_PATH.
  evidence [options]   Expand ReposVul, generate OpenClaw evidence/edges,
                        build the JSONL dataset and prepare roles in Jev mode.
    --split-strategy   project (default, paper quotas), stratified or chronological
    --context-mode     agent-repo (default), reposvul or patch-files
    --evidence-protocol  openclaw (default) or main5-compatible for target windows

Environment overrides:
  ROLE_MODE (jev by default, or learned), ROLES_PATH, STAGE1_EPOCH,
  TYPESAFE_API_KEY, JEV_MODEL, JEV_WORKERS, JEV_CACHE_ONLY (1 for offline training),
  DATA_PATH, RUN_NAME, SEED, GPU_ID, STAGE1_EPOCHS, STAGE2_EPOCHS,
  BATCH_SIZE, ENCODER_LR, HEAD_LR, CLASS_WEIGHT_MULTIPLIER, LAMBDA_CF,
  CF_MARGIN, TOP_K, PYTHON_BIN, EVIDENCE_INPUT, EVIDENCE_OUTPUT,
  EVIDENCE_WORK_DIR, EVIDENCE_SPLIT_SEED, EVIDENCE_SPLIT_STRATEGY, OPENCLAW_MODEL.
EOF
}

MODE="${1:-train}"
if [[ "$MODE" == "-h" || "$MODE" == "--help" ]]; then
  usage
  exit 0
fi
shift || true

require_data() {
  if [[ ! -f "$DATA_PATH" ]]; then
    echo "Dataset not found: $DATA_PATH" >&2
    exit 2
  fi
}

run_roles() {
  local dataset="$1"
  "$PYTHON_BIN" code/pipelines/generate_jev_roles.py \
    --data "$dataset" \
    --output "${ROLES_PATH:-$(dirname "$dataset")/roles.json}" \
    --model "$JEV_MODEL" \
    --workers "$JEV_WORKERS"
}

prepare_training() {
  require_data
  if [[ "$ROLE_MODE" == jev && "$JEV_CACHE_ONLY" != 1 ]]; then
    run_roles "$DATA_PATH"
  fi
}

run_stage1() {
  prepare_training
  "$PYTHON_BIN" code/pipelines/train_stage1.py \
    "${INPUT_ARGS[@]}" \
    --data "$DATA_PATH" \
    --name "$RUN_NAME" \
    --epochs "$STAGE1_EPOCHS" \
    --batch-size "$BATCH_SIZE" \
    --encoder-lr "$ENCODER_LR" \
    --head-lr "$HEAD_LR" \
    --class-weight-multiplier "$CLASS_WEIGHT_MULTIPLIER" \
    --seed "$SEED"
}

run_stage2() {
  local selected="${STAGE1_EPOCH:-}"
  if [[ -z "$selected" ]]; then
    selected=$("$PYTHON_BIN" -c '
import json, sys
result = json.load(open(sys.argv[1]))
if result.get("role_mode") != sys.argv[2]:
    sys.exit("Stage I and II role modes differ")
epochs = result["epochs"]
print(max(epochs, key=lambda e: (epochs[e]["val"]["metrics"]["f1"], -int(e))))
' "experiments/checkpoints/main/${RUN_NAME}_stage1_softmax_epochs_results.json" "$ROLE_MODE")
  fi
  local stage1_checkpoint="experiments/checkpoints/main/${RUN_NAME}_stage1_epoch${selected}.pt"
  if [[ ! -f "$stage1_checkpoint" ]]; then
    echo "Stage I checkpoint not found: $stage1_checkpoint" >&2
    exit 2
  fi
  if [[ "$MODE" == stage2 ]]; then
    prepare_training
  fi
  "$PYTHON_BIN" code/pipelines/train_stage2.py \
    "${INPUT_ARGS[@]}" \
    --data "$DATA_PATH" \
    --name "${RUN_NAME}_from_stage1epoch${selected}" \
    --resume-stage1 "$stage1_checkpoint" \
    --epochs "$STAGE2_EPOCHS" \
    --batch-size "$BATCH_SIZE" \
    --encoder-lr "$ENCODER_LR" \
    --head-lr "$HEAD_LR" \
    --class-weight-multiplier "$CLASS_WEIGHT_MULTIPLIER" \
    --lambda-cf "$LAMBDA_CF" \
    --cf-margin "$CF_MARGIN" \
    --top-fraction 1.0 \
    --min-top-k "$TOP_K" \
    --max-top-k "$TOP_K" \
    --selection-metric f1 \
    --seed "$SEED"
}

run_evidence() {
  local input="$EVIDENCE_INPUT"
  local output="$EVIDENCE_OUTPUT"
  local work_dir="$EVIDENCE_WORK_DIR"
  local model="$OPENCLAW_MODEL"
  local split_seed="$EVIDENCE_SPLIT_SEED"
  local split_strategy="$EVIDENCE_SPLIT_STRATEGY"
  local prepare_script
  local -a openclaw_args=()

  while [[ $# -gt 0 ]]; do
    case "$1" in
      --input)
        input="$2"
        shift 2
        ;;
      --output)
        output="$2"
        shift 2
        ;;
      --work-dir)
        work_dir="$2"
        shift 2
        ;;
      --model)
        model="$2"
        shift 2
        ;;
      --split-seed)
        split_seed="$2"
        shift 2
        ;;
      --split-strategy)
        split_strategy="${2:?Expected project, stratified or chronological after --split-strategy}"
        shift 2
        ;;
      *)
        openclaw_args+=("$1")
        shift
        ;;
    esac
  done
  case "$split_strategy" in
    stratified) prepare_script=code/pipelines/prepare_reposvul_input.py ;;
    project) prepare_script=code/pipelines/prepare_reposvul_input_project.py ;;
    chronological|temporal) prepare_script=code/pipelines/prepare_reposvul_input_temporal.py ;;
    *) echo "Invalid split strategy: $split_strategy (expected project, stratified or chronological)" >&2; exit 2 ;;
  esac
  if [[ ! -f "$input" ]]; then
    echo "Evidence input not found: $input" >&2
    exit 2
  fi
  local template="$work_dir/input_template.jsonl"
  mkdir -p "$work_dir"
  "$PYTHON_BIN" "$prepare_script" \
    --input "$input" \
    --output "$template" \
    --seed "$split_seed"
  "$PYTHON_BIN" code/openclaw_evidence.py \
    --input "$template" \
    --output "$work_dir/openclaw_responses.jsonl" \
    --node-cache-dir "$work_dir/nodes" \
    --edge-cache-dir "$work_dir/edges" \
    --model "$model" \
    ${openclaw_args[@]+"${openclaw_args[@]}"}
  "$PYTHON_BIN" code/pipelines/build_dataset.py \
    --node-dir "$work_dir/nodes" \
    --edge-dir "$work_dir/edges" \
    --dataset "$template" "$output"
  if [[ "$ROLE_MODE" == jev && "$JEV_CACHE_ONLY" != 1 ]]; then
    run_roles "$output"
  fi
}

case "$MODE" in
  roles)
    require_data
    run_roles "$DATA_PATH"
    ;;
  train)
    run_stage1
    run_stage2
    ;;
  stage1)
    run_stage1
    ;;
  stage2)
    run_stage2
    ;;
  evidence)
    run_evidence "$@"
    ;;
  *)
    usage >&2
    exit 2
    ;;
esac
