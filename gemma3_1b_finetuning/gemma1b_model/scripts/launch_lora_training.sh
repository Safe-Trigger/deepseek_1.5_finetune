#!/bin/bash
# Launch script for Gemma-3-1b LoRA fine-tuning

set -e

# Default parameters
MODEL_NAME="google/gemma-3-1b-it"
OUTPUT_DIR="models/finetuned/gemma3_method2_model2_lora"
TRAIN_FILE="gemma3_1b_finetuning/gemma1b_model/datasets/gemma1b_train.jsonl"
VAL_FILE="gemma3_1b_finetuning/gemma1b_model/datasets/gemma1b_val.jsonl"
WANDB_PROJECT="gemma3-1b-lora-anonymization"

# Enable GPU memory optimizations
export PYTORCH_CUDA_ALLOC_CONF="expandable_segments:True"

# Run the training script
python gemma3_1b_finetuning/gemma1b_model/scripts/train_gemma1b_lora.py \
    --model-name "$MODEL_NAME" \
    --output-dir "$OUTPUT_DIR" \
    --train-file "$TRAIN_FILE" \
    --validation-file "$VAL_FILE" \
    --wandb-project "$WANDB_PROJECT" \
    --gradient-checkpointing \
    --bf16