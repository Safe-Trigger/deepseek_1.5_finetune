#!/usr/bin/env bash
set -euo pipefail

PROJECT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
VENV_PATH="$PROJECT_ROOT/.venv/bin/activate"

if [[ ! -f "$VENV_PATH" ]]; then
  echo "Virtual environment not found at $VENV_PATH" >&2
  exit 1
fi

# Activate environment
# shellcheck disable=SC1090
source "$VENV_PATH"

ENV_FILE="$PROJECT_ROOT/.env"
if [[ -f "$ENV_FILE" ]]; then
  set -a
  # shellcheck disable=SC1091
  source "$ENV_FILE"
  set +a
fi

export WANDB_PROJECT="${WANDB_PROJECT:-deepseek_r1_finetune}"
export WANDB_DIR="${WANDB_DIR:-$PROJECT_ROOT/wandb}"
export HF_HOME="${HF_HOME:-$PROJECT_ROOT/models/base/.cache}"
export TOKENIZERS_PARALLELISM="false"
export PYTORCH_ALLOC_CONF="expandable_segments:True"

if [[ -z "${WANDB_API_KEY:-}" ]]; then
  export WANDB_MODE="offline"
  echo "WANDB_API_KEY not set. Running Weights & Biases in offline mode." >&2
fi

MODEL_NAME="${MODEL_NAME:-deepseek-ai/DeepSeek-R1-Distill-Qwen-1.5B}"
RUN_NAME="${MODEL3_RUN_NAME:-deepseek-r1-1p5b-model3}"
OUTPUT_DIR="$PROJECT_ROOT/models/finetuned/$RUN_NAME"
TRAIN_FILE="${MODEL3_TRAIN_FILE:-$PROJECT_ROOT/data/model3_train.jsonl}"
EVAL_FILE="${MODEL3_EVAL_FILE:-$PROJECT_ROOT/data/model3_val.jsonl}"

COMMON_ARGS=(
  --model-name "$MODEL_NAME"
  --base-model-dir "$PROJECT_ROOT/models/base"
  --output-dir "$OUTPUT_DIR"
  --train-file "$TRAIN_FILE"
  --eval-file "$EVAL_FILE"
  --max-seq-length "${MODEL3_MAX_SEQ_LENGTH:-2048}"
  --per-device-train-batch-size "${MODEL3_PER_DEVICE_TRAIN_BATCH_SIZE:-2}"
  --per-device-eval-batch-size "${MODEL3_PER_DEVICE_EVAL_BATCH_SIZE:-2}"
  --gradient-accumulation-steps "${MODEL3_GRADIENT_ACCUMULATION_STEPS:-4}"
  --learning-rate "${MODEL3_LEARNING_RATE:-2e-5}"
  --num-train-epochs "${MODEL3_NUM_TRAIN_EPOCHS:-3}"
  --weight-decay "${MODEL3_WEIGHT_DECAY:-0.1}"
  --warmup-ratio "${MODEL3_WARMUP_RATIO:-0.03}"
  --logging-steps "${MODEL3_LOGGING_STEPS:-25}"
  --save-steps "${MODEL3_SAVE_STEPS:-500}"
  --eval-steps "${MODEL3_EVAL_STEPS:-500}"
  --report-to "${MODEL3_REPORT_TO:-wandb}"
  --gradient-checkpointing
  --early-stopping-patience "${MODEL3_EARLY_STOPPING_PATIENCE:-0}"
  --early-stopping-threshold "${MODEL3_EARLY_STOPPING_THRESHOLD:-0.0}"
)

if [[ "${MODEL3_FORCE_BF16:-false}" == "true" ]]; then
  COMMON_ARGS+=(--bf16)
elif [[ "${MODEL3_FORCE_FP16:-false}" == "true" ]]; then
  COMMON_ARGS+=(--fp16)
fi

USE_DEEPSPEED="${USE_DEEPSPEED:-auto}"
if [[ "$USE_DEEPSPEED" == "auto" ]]; then
  if command -v nvcc >/dev/null 2>&1 || { [[ -n "${CUDA_HOME:-}" ]] && [[ -d "$CUDA_HOME" ]]; }; then
    USE_DEEPSPEED="true"
  else
    echo "CUDA toolkit not detected; running without DeepSpeed." >&2
    USE_DEEPSPEED="false"
  fi
fi

if [[ "$USE_DEEPSPEED" == "true" ]]; then
  accelerate launch \
    --config_file "$PROJECT_ROOT/configs/accelerate_config.yaml" \
    --deepspeed_config_file "$PROJECT_ROOT/configs/deepspeed_stage2.json" \
    "$PROJECT_ROOT/scripts/training/train.py" \
      "${COMMON_ARGS[@]}"
else
  python "$PROJECT_ROOT/scripts/training/train.py" "${COMMON_ARGS[@]}"
fi
