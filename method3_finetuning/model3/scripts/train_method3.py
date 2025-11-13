#!/usr/bin/env python3
"""
Method 3 Training Script: Clean anonymization-only fine-tuning with advanced techniques.
Implements best practices to prevent reasoning leakage and garbage outputs.
"""

import argparse
import logging
import os
import re
import sys
from pathlib import Path
from typing import Dict, Optional

import torch
from datasets import load_dataset
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    DataCollatorForSeq2Seq,
    EarlyStoppingCallback,
    Trainer,
    TrainingArguments,
    set_seed,
)
from transformers.trainer_utils import get_last_checkpoint

PROJECT_ROOT = Path(__file__).resolve().parents[3]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.append(str(PROJECT_ROOT))

from method3_finetuning.common.constants import METHOD3_SYSTEM_PROMPT
from method3_finetuning.common.utils import ensure_special_tokens

LOGGER = logging.getLogger("method3_train")

# Default paths
DEFAULT_TRAIN_FILE = Path(__file__).resolve().parents[1] / "datasets" / "method3_train.jsonl"
DEFAULT_VAL_FILE = Path(__file__).resolve().parents[1] / "datasets" / "method3_val.jsonl"
DEFAULT_OUTPUT_DIR = Path("models/method3/model3")


def load_env_file(path: Path) -> None:
    """Load environment variables from .env file."""
    if not path or not path.exists():
        return
    
    try:
        for line in path.read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if not line or line.startswith("#") or "=" not in line:
                continue
            key, value = line.split("=", 1)
            key = key.strip()
            if key:
                os.environ.setdefault(key, value.strip())
    except OSError as exc:
        LOGGER.warning("Failed to read .env file at %s: %s", path, exc)


def configure_logging(level: str) -> None:
    """Configure logging with proper format."""
    logging.basicConfig(
        level=getattr(logging, level.upper(), logging.INFO),
        format="%(asctime)s - %(name)s - %(levelname)s - %(message)s"
    )


def parse_args() -> argparse.Namespace:
    """Parse command line arguments."""
    parser = argparse.ArgumentParser(description=__doc__)
    
    # Model and data
    parser.add_argument("--model-name", type=str, default="deepseek-ai/DeepSeek-R1-Distill-Qwen-1.5B", 
                       help="Base model name or local path")
    parser.add_argument("--cache-dir", type=Path, default=Path("models/base"), 
                       help="Cache directory for base model")
    parser.add_argument("--train-file", type=Path, default=DEFAULT_TRAIN_FILE, 
                       help="Training JSONL file")
    parser.add_argument("--validation-file", type=Path, default=DEFAULT_VAL_FILE, 
                       help="Validation JSONL file")
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR, 
                       help="Output directory for checkpoints")
    
    # Training parameters (Method 3 specific - GPU memory optimized)
    parser.add_argument("--max-seq-length", type=int, default=1024, 
                       help="Maximum sequence length (reduced for memory)")
    parser.add_argument("--per-device-train-batch-size", type=int, default=2, 
                       help="Training batch size per device (reduced for memory)")
    parser.add_argument("--per-device-eval-batch-size", type=int, default=2, 
                       help="Evaluation batch size per device (reduced for memory)")
    parser.add_argument("--gradient-accumulation-steps", type=int, default=8, 
                       help="Gradient accumulation steps (increased to maintain effective batch size)")
    parser.add_argument("--learning-rate", type=float, default=1e-5, 
                       help="Learning rate")
    parser.add_argument("--weight-decay", type=float, default=0.1, 
                       help="Weight decay")
    parser.add_argument("--num-train-epochs", type=float, default=12.0, 
                       help="Number of training epochs")
    parser.add_argument("--warmup-ratio", type=float, default=0.05, 
                       help="Warmup ratio (5% of total steps)")
    parser.add_argument("--max-grad-norm", type=float, default=1.0, 
                       help="Gradient clipping norm")
    
    # Regularization
    parser.add_argument("--label-smoothing", type=float, default=0.05, 
                       help="Label smoothing factor")
    parser.add_argument("--dropout", type=float, default=0.1, 
                       help="Dropout rate if supported")
    
    # Logging and evaluation
    parser.add_argument("--logging-steps", type=int, default=100, 
                       help="Log every N steps")
    parser.add_argument("--eval-steps", type=int, default=200, 
                       help="Evaluate every N steps")
    parser.add_argument("--save-steps", type=int, default=200, 
                       help="Save checkpoint every N steps")
    
    # Early stopping
    parser.add_argument("--early-stopping-patience", type=int, default=2, 
                       help="Early stopping patience")
    parser.add_argument("--early-stopping-threshold", type=float, default=0.01, 
                       help="Early stopping threshold")
    
    # Technical settings
    parser.add_argument("--seed", type=int, default=42, help="Random seed")
    parser.add_argument("--bf16", action="store_true", help="Use bfloat16")
    parser.add_argument("--fp16", action="store_true", help="Use float16")
    parser.add_argument("--gradient-checkpointing", action="store_true", 
                       help="Enable gradient checkpointing")
    parser.add_argument("--dataloader-num-workers", type=int, default=0, 
                       help="Number of dataloader workers (reduced for memory)")
    
    # Logging and tracking
    parser.add_argument("--log-level", type=str, default="INFO", 
                       choices=["DEBUG", "INFO", "WARNING", "ERROR"])
    parser.add_argument("--wandb-project", type=str, default="method3-anonymization", 
                       help="W&B project name")
    parser.add_argument("--wandb-entity", type=str, default=None, 
                       help="W&B entity/organization")
    parser.add_argument("--run-name", type=str, default=None, 
                       help="Run name for logging")
    parser.add_argument("--disable-wandb", action="store_true", 
                       help="Disable W&B logging")
    parser.add_argument("--env-file", type=Path, default=PROJECT_ROOT / ".env", 
                       help="Path to .env file")
    
    # Resume training
    parser.add_argument("--resume-from-checkpoint", type=str, default=None, 
                       help="Resume from checkpoint path")
    
    # Advanced settings for preventing garbage outputs
    parser.add_argument("--lr-scheduler", type=str, default="cosine", 
                       choices=["linear", "cosine"], help="Learning rate scheduler")
    parser.add_argument("--save-total-limit", type=int, default=3, 
                       help="Maximum number of checkpoints to keep")
    
    return parser.parse_args()


def resolve_dtype(force_bf16: bool, force_fp16: bool) -> torch.dtype:
    """Resolve the optimal data type."""
    if force_bf16:
        return torch.bfloat16
    if force_fp16:
        return torch.float16
    if torch.cuda.is_available():
        return torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
    return torch.float32


def tokenize_sample(tokenizer, messages, max_length: int) -> Dict[str, torch.Tensor]:
    """
    Tokenize a sample with proper masking for instruction following.
    Only the assistant response is trained on.
    """
    # Apply chat template to full conversation
    conversation = tokenizer.apply_chat_template(
        messages, tokenize=False, add_generation_prompt=False
    )
    
    # Tokenize full conversation
    tokenized = tokenizer(
        conversation, 
        truncation=True, 
        max_length=max_length, 
        padding=False,
        add_special_tokens=True
    )
    
    # Create prompt (everything except assistant response)
    prompt_messages = messages[:-1]  # All but last (assistant) message
    prompt = tokenizer.apply_chat_template(
        prompt_messages, tokenize=False, add_generation_prompt=True
    )
    
    # Tokenize prompt to find where assistant response starts
    prompt_tokenized = tokenizer(
        prompt, 
        truncation=True, 
        max_length=max_length, 
        padding=False,
        add_special_tokens=True
    )
    
    prompt_length = len(prompt_tokenized["input_ids"])
    
    # Create labels - mask everything before assistant response
    labels = tokenized["input_ids"].copy()
    for i in range(min(prompt_length, len(labels))):
        labels[i] = -100
    
    tokenized["labels"] = labels
    return tokenized


def preprocess_dataset(dataset, tokenizer, max_length: int):
    """Preprocess dataset with tokenization and proper masking."""
    def _tokenize(batch):
        return tokenize_sample(tokenizer, batch["messages"], max_length)
    
    return dataset.map(_tokenize, remove_columns=dataset.column_names)


def setup_model_and_tokenizer(args: argparse.Namespace) -> tuple:
    """Setup model and tokenizer with proper configuration."""
    
    # Load tokenizer
    tokenizer = AutoTokenizer.from_pretrained(
        args.model_name,
        cache_dir=args.cache_dir,
        use_fast=True,
        trust_remote_code=True
    )
    
    # Set padding token
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    
    # Add special tokens if needed
    ensure_special_tokens(tokenizer)
    
    # Determine dtype
    dtype = resolve_dtype(args.bf16, args.fp16)
    LOGGER.info(f"Using dtype: {dtype}")
    
    # Load model
    model = AutoModelForCausalLM.from_pretrained(
        args.model_name,
        cache_dir=args.cache_dir,
        torch_dtype=dtype,
        attn_implementation="sdpa",  # Use SDPA instead of flash_attention_2
        trust_remote_code=True
    )
    
    # Resize embeddings if we added tokens
    if len(tokenizer) > model.config.vocab_size:
        model.resize_token_embeddings(len(tokenizer))
        LOGGER.info(f"Resized embeddings to {len(tokenizer)}")
    
    # Enable gradient checkpointing if requested
    if args.gradient_checkpointing:
        model.gradient_checkpointing_enable()
        if hasattr(model, "enable_input_require_grads"):
            model.enable_input_require_grads()
    
    return model, tokenizer


def create_training_arguments(args: argparse.Namespace) -> TrainingArguments:
    """Create training arguments with all Method 3 specifications."""
    
    # Set up W&B environment
    if not args.disable_wandb:
        if args.wandb_project:
            os.environ.setdefault("WANDB_PROJECT", args.wandb_project)
        if args.wandb_entity:
            os.environ.setdefault("WANDB_ENTITY", args.wandb_entity)
        if args.run_name:
            os.environ.setdefault("WANDB_RUN_NAME", args.run_name)
    
    # Determine report_to
    report_to = [] if args.disable_wandb else ["wandb"]
    
    return TrainingArguments(
        output_dir=str(args.output_dir),
        overwrite_output_dir=True,
        
        # Training parameters
        num_train_epochs=args.num_train_epochs,
        per_device_train_batch_size=args.per_device_train_batch_size,
        per_device_eval_batch_size=args.per_device_eval_batch_size,
        gradient_accumulation_steps=args.gradient_accumulation_steps,
        
        # Learning rate and optimization
        learning_rate=args.learning_rate,
        weight_decay=args.weight_decay,
        warmup_ratio=args.warmup_ratio,
        lr_scheduler_type=args.lr_scheduler,
        max_grad_norm=args.max_grad_norm,
        
        # Regularization
        label_smoothing_factor=args.label_smoothing,
        
        # Evaluation and saving (use eval_strategy instead of evaluation_strategy)
        eval_strategy="steps",
        eval_steps=args.eval_steps,
        save_strategy="steps",
        save_steps=args.save_steps,
        save_total_limit=args.save_total_limit,
        load_best_model_at_end=True,
        metric_for_best_model="eval_loss",
        greater_is_better=False,
        
        # Logging
        logging_steps=args.logging_steps,
        report_to=report_to,
        run_name=args.run_name,
        
        # Technical settings
        seed=args.seed,
        data_seed=args.seed,
        bf16=args.bf16,
        fp16=args.fp16,
        gradient_checkpointing=args.gradient_checkpointing,
        dataloader_num_workers=args.dataloader_num_workers,
        
        # Stability improvements
        torch_compile=False,  # Can cause issues with some models
        ddp_find_unused_parameters=False,
        remove_unused_columns=False,
        
        # Memory optimization
        dataloader_pin_memory=False,  # Reduces GPU memory usage
        group_by_length=True,  # Group similar length sequences for efficiency
        
        # Prediction loss only for clean training
        prediction_loss_only=True,
    )


def validate_datasets(train_file: Path, val_file: Path) -> None:
    """Validate that dataset files exist and are not empty."""
    if not train_file.exists():
        raise FileNotFoundError(f"Training file not found: {train_file}")
    if not val_file.exists():
        raise FileNotFoundError(f"Validation file not found: {val_file}")
    
    # Check if files are not empty
    if train_file.stat().st_size == 0:
        raise ValueError(f"Training file is empty: {train_file}")
    if val_file.stat().st_size == 0:
        raise ValueError(f"Validation file is empty: {val_file}")


def log_training_info(model, tokenizer, train_dataset, val_dataset, args):
    """Log important training information."""
    LOGGER.info("="*60)
    LOGGER.info("METHOD 3 TRAINING CONFIGURATION")
    LOGGER.info("="*60)
    LOGGER.info(f"Model: {args.model_name}")
    LOGGER.info(f"Training samples: {len(train_dataset)}")
    LOGGER.info(f"Validation samples: {len(val_dataset)}")
    LOGGER.info(f"Max sequence length: {args.max_seq_length}")
    LOGGER.info(f"Batch size: {args.per_device_train_batch_size}")
    LOGGER.info(f"Gradient accumulation: {args.gradient_accumulation_steps}")
    LOGGER.info(f"Effective batch size: {args.per_device_train_batch_size * args.gradient_accumulation_steps}")
    LOGGER.info(f"Learning rate: {args.learning_rate}")
    LOGGER.info(f"Weight decay: {args.weight_decay}")
    LOGGER.info(f"Epochs: {args.num_train_epochs}")
    LOGGER.info(f"Warmup ratio: {args.warmup_ratio}")
    LOGGER.info(f"Label smoothing: {args.label_smoothing}")
    LOGGER.info(f"Gradient clipping: {args.max_grad_norm}")
    LOGGER.info(f"LR scheduler: {args.lr_scheduler}")
    LOGGER.info(f"Early stopping patience: {args.early_stopping_patience}")
    LOGGER.info(f"Output directory: {args.output_dir}")
    LOGGER.info(f"W&B logging: {'Disabled' if args.disable_wandb else 'Enabled'}")
    if not args.disable_wandb:
        LOGGER.info(f"W&B project: {args.wandb_project}")
        LOGGER.info(f"Run name: {args.run_name or 'Auto-generated'}")
    LOGGER.info("="*60)
    
    # Log model info
    param_count = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    LOGGER.info(f"Total parameters: {param_count:,}")
    LOGGER.info(f"Trainable parameters: {trainable_params:,}")
    LOGGER.info(f"Vocabulary size: {len(tokenizer)}")
    LOGGER.info("="*60)


def main():
    """Main training function."""
    args = parse_args()
    configure_logging(args.log_level)
    
    # Set seeds for reproducibility
    set_seed(args.seed)
    
    # GPU memory optimizations
    os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
        # Enable memory efficient attention
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
    
    # Load environment variables
    load_env_file(args.env_file)
    
    # Validate datasets
    validate_datasets(args.train_file, args.validation_file)
    
    # Create output directory
    args.output_dir.mkdir(parents=True, exist_ok=True)
    
    # Disable tokenizers parallelism to avoid warnings
    os.environ["TOKENIZERS_PARALLELISM"] = "false"
    
    # Setup model and tokenizer
    LOGGER.info("Loading model and tokenizer...")
    model, tokenizer = setup_model_and_tokenizer(args)
    
    # Load datasets
    LOGGER.info("Loading datasets...")
    dataset = load_dataset(
        "json",
        data_files={
            "train": str(args.train_file),
            "validation": str(args.validation_file)
        }
    )
    
    # Preprocess datasets
    LOGGER.info("Preprocessing datasets...")
    train_dataset = preprocess_dataset(dataset["train"], tokenizer, args.max_seq_length)
    val_dataset = preprocess_dataset(dataset["validation"], tokenizer, args.max_seq_length)
    
    # Log training information
    log_training_info(model, tokenizer, train_dataset, val_dataset, args)
    
    # Create data collator
    data_collator = DataCollatorForSeq2Seq(
        tokenizer=tokenizer,
        model=model,
        padding=True,
        pad_to_multiple_of=8,  # For better performance on GPU
    )
    
    # Create training arguments
    training_args = create_training_arguments(args)
    
    # Setup callbacks
    callbacks = []
    if args.early_stopping_patience > 0:
        callbacks.append(
            EarlyStoppingCallback(
                early_stopping_patience=args.early_stopping_patience,
                early_stopping_threshold=args.early_stopping_threshold,
            )
        )
    
    # Create trainer
    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=train_dataset,
        eval_dataset=val_dataset,
        tokenizer=tokenizer,
        data_collator=data_collator,
        callbacks=callbacks,
    )
    
    # Resume from checkpoint if specified
    checkpoint = None
    if args.resume_from_checkpoint:
        checkpoint = args.resume_from_checkpoint
    else:
        # Auto-resume from last checkpoint
        checkpoint = get_last_checkpoint(str(args.output_dir))
        if checkpoint:
            LOGGER.info(f"Found checkpoint at {checkpoint}, resuming training...")
    
    # Start training
    LOGGER.info("Starting training...")
    trainer.train(resume_from_checkpoint=checkpoint)
    
    # Save final model
    LOGGER.info("Saving final model...")
    trainer.save_model(str(args.output_dir))
    tokenizer.save_pretrained(str(args.output_dir))
    
    # Log final metrics
    final_metrics = trainer.evaluate()
    LOGGER.info("Final evaluation metrics:")
    for key, value in final_metrics.items():
        LOGGER.info(f"  {key}: {value:.4f}")
    
    LOGGER.info("Training completed successfully!")
    LOGGER.info(f"Model saved to: {args.output_dir}")


if __name__ == "__main__":
    main()