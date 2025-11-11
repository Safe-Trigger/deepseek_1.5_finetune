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
export WANDB_DIR="${WANDB_DIR:-$PROJECT_ROOT/wandb}" # keeps wandb logs within repo
export HF_HOME="${HF_HOME:-$PROJECT_ROOT/models/base/.cache}"
export TOKENIZERS_PARALLELISM="false"
export PYTORCH_ALLOC_CONF="expandable_segments:True"

if [[ -z "${WANDB_API_KEY:-}" ]]; then
  export WANDB_MODE="offline"
  echo "WANDB_API_KEY not set. Running Weights & Biases in offline mode." >&2
fi

MODEL_NAME="${MODEL_NAME:-deepseek-ai/DeepSeek-R1-Distill-Qwen-1.5B}"
RUN_NAME="${RUN_NAME:-deepseek-r1-1p5b-finetuned}"
OUTPUT_DIR="$PROJECT_ROOT/models/finetuned/$RUN_NAME"

COMMON_ARGS=(
  --model-name "$MODEL_NAME"
  --base-model-dir "$PROJECT_ROOT/models/base"
  --output-dir "$OUTPUT_DIR"
  --train-file "$PROJECT_ROOT/datasets/model1_train.jsonl"
  --eval-file "$PROJECT_ROOT/datasets/model1_val.jsonl"
  --max-seq-length "${MAX_SEQ_LENGTH:-2048}"
  --per-device-train-batch-size "${PER_DEVICE_TRAIN_BATCH_SIZE:-2}"
  --per-device-eval-batch-size "${PER_DEVICE_EVAL_BATCH_SIZE:-2}"
  --gradient-accumulation-steps "${GRADIENT_ACCUMULATION_STEPS:-4}"
  --learning-rate "${LEARNING_RATE:-2e-5}"
  --num-train-epochs "${NUM_TRAIN_EPOCHS:-3}"
  --weight-decay "${WEIGHT_DECAY:-0.1}"
  --warmup-ratio "${WARMUP_RATIO:-0.03}"
  --logging-steps "${LOGGING_STEPS:-25}"
  --save-steps "${SAVE_STEPS:-500}"
  --eval-steps "${EVAL_STEPS:-500}"
  --report-to "${REPORT_TO:-wandb}"
  --gradient-checkpointing
  --early-stopping-patience "${EARLY_STOPPING_PATIENCE:-0}"
  --early-stopping-threshold "${EARLY_STOPPING_THRESHOLD:-0.0}"
)

USE_DEEPSPEED="${USE_DEEPSPEED:-auto}"
if [[ "$USE_DEEPSPEED" == "auto" ]]; then
  if command -v nvcc >/dev/null 2>&1 || [[ -n "${CUDA_HOME:-}" && -d "$CUDA_HOME" ]]; then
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
