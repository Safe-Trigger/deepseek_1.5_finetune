#!/usr/bin/env python3
"""Method 3 training script with clean anonymization-only format and regularization."""
from __future__ import annotations

import argparse
import inspect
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
)

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_DATASET_DIR = Path(__file__).resolve().parents[1] / "datasets"
DEFAULT_TRAIN_FILE = DEFAULT_DATASET_DIR / "method3_train.jsonl"
DEFAULT_VAL_FILE = DEFAULT_DATASET_DIR / "method3_val.jsonl"

if str(PROJECT_ROOT) not in sys.path:
    sys.path.append(str(PROJECT_ROOT))

from method3_finetuning.common.utils import ensure_special_tokens

LOGGER = logging.getLogger("method3_train")


def load_env_file(path: Path) -> None:
    """Load environment variables from file."""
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
    """Configure logging."""
    logging.basicConfig(
        level=getattr(logging, level.upper(), logging.INFO),
        format="%(levelname)s: %(message)s"
    )


def parse_args() -> argparse.Namespace:
    """Parse command line arguments."""
    parser = argparse.ArgumentParser(description=__doc__)
    
    # Model and data args
    parser.add_argument("--model-name", type=str, default="deepseek-ai/DeepSeek-R1-Distill-Qwen-1.5B", help="Base model name or local path.")
    parser.add_argument("--cache-dir", type=Path, default=Path("models/base"), help="Cache directory for base model/tokenizer.")
    parser.add_argument("--train-file", type=Path, default=DEFAULT_TRAIN_FILE, help="Method 3 training JSONL file.")
    parser.add_argument("--validation-file", type=Path, default=DEFAULT_VAL_FILE, help="Method 3 validation JSONL file.")
    parser.add_argument("--output-dir", type=Path, default=Path("models/method3"), help="Directory to store checkpoints.")
    
    # Training hyperparameters (Method 3 recommended values)
    parser.add_argument("--max-seq-length", type=int, default=1792, help="Maximum sequence length.")
    parser.add_argument("--per-device-train-batch-size", type=int, default=8, help="Train batch size per device.")
    parser.add_argument("--per-device-eval-batch-size", type=int, default=8, help="Eval batch size per device.")
    parser.add_argument("--gradient-accumulation-steps", type=int, default=2, help="Gradient accumulation steps.")
    parser.add_argument("--learning-rate", type=float, default=1e-5, help="Learning rate.")
    parser.add_argument("--weight-decay", type=float, default=0.1, help="Weight decay.")
    parser.add_argument("--num-train-epochs", type=float, default=12.0, help="Number of training epochs.")
    parser.add_argument("--warmup-ratio", type=float, default=0.05, help="Warmup ratio (5% of total steps).")
    parser.add_argument("--max-grad-norm", type=float, default=1.0, help="Gradient clipping max norm.")
    parser.add_argument("--label-smoothing-factor", type=float, default=0.05, help="Label smoothing factor.")
    
    # Logging and evaluation
    parser.add_argument("--logging-steps", type=int, default=100, help="Log every N steps.")
    parser.add_argument("--eval-steps", type=int, default=200, help="Evaluate every N steps.")
    parser.add_argument("--save-steps", type=int, default=200, help="Save checkpoint every N steps.")
    
    # Early stopping
    parser.add_argument("--early-stopping-patience", type=int, default=2, help="Early stopping patience.")
    parser.add_argument("--early-stopping-threshold", type=float, default=0.0, help="Early stopping threshold.")
    
    # Other settings
    parser.add_argument("--seed", type=int, default=42, help="Random seed.")
    parser.add_argument("--bf16", action="store_true", help="Use bfloat16 precision.")
    parser.add_argument("--fp16", action="store_true", help="Use float16 precision.")
    parser.add_argument("--gradient-checkpointing", action="store_true", help="Use gradient checkpointing.")
    parser.add_argument("--log-level", type=str, default="INFO", help="Logging level.")
    
    # Weights & Biases
    parser.add_argument("--report-to", nargs="*", default=["wandb"], help="Integration targets for logging.")
    parser.add_argument("--wandb-project", type=str, default=None, help="W&B project name.")
    parser.add_argument("--wandb-entity", type=str, default=None, help="W&B entity/organization.")
    parser.add_argument("--run-name", type=str, default=None, help="Run name for logging.")
    parser.add_argument("--disable-wandb", action="store_true", help="Disable W&B logging.")
    parser.add_argument("--env-file", type=Path, default=PROJECT_ROOT / ".env", help="Path to .env file.")
    
    # Output quality check
    parser.add_argument("--format-check-samples", type=int, default=64, help="Number of samples to check for clean output.")
    parser.add_argument("--format-check-max-new-tokens", type=int, default=512, help="Max tokens for format checking.")
    
    return parser.parse_args()


def resolve_dtype(force_bf16: bool, force_fp16: bool) -> torch.dtype:
    """Resolve the appropriate dtype for training."""
    if force_bf16:
        return torch.bfloat16
    if force_fp16:
        return torch.float16
    if torch.cuda.is_available():
        return torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
    return torch.float32


def tokenize_sample(tokenizer, messages, max_length: int) -> Dict[str, torch.Tensor]:
    """Tokenize a conversation sample with proper masking."""
    # Apply chat template to get full conversation
    conversation = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=False)
    tokenized = tokenizer(conversation, truncation=True, max_length=max_length, padding=False, add_special_tokens=True)
    
    # Mask user/system tokens by computing prefix length
    user_only = tokenizer.apply_chat_template(messages[:-1], tokenize=False, add_generation_prompt=True)
    user_tokenized = tokenizer(user_only, truncation=True, max_length=max_length, padding=False, add_special_tokens=True)
    user_len = len(user_tokenized["input_ids"]) if user_only else 0
    
    # Create labels with masked prefix
    labels = tokenized["input_ids"].copy()
    for idx in range(min(user_len, len(labels))):
        labels[idx] = -100
    
    tokenized["labels"] = labels
    return tokenized


def preprocess_dataset(dataset, tokenizer, max_length: int):
    """Preprocess dataset by tokenizing messages."""
    def _map(batch):
        return tokenize_sample(tokenizer, batch["messages"], max_length)
    
    return dataset.map(_map, remove_columns=dataset.column_names)


def find_local_snapshot(model_name: str, cache_dir: Path) -> Optional[Path]:
    """Find local model snapshot if available."""
    if not cache_dir or not cache_dir.exists():
        return None
    
    sanitized = model_name.replace("/", "--")
    potential_roots = [cache_dir / sanitized, cache_dir / f"models--{sanitized}"]
    
    candidates = []
    for root in potential_roots:
        snapshot_root = root / "snapshots"
        if snapshot_root.exists():
            candidates.extend(sorted(snapshot_root.iterdir(), key=lambda p: p.stat().st_mtime, reverse=True))
        if root.exists():
            candidates.append(root)
    
    seen = set()
    for candidate in candidates:
        if candidate in seen:
            continue
        seen.add(candidate)
        if not (candidate / "config.json").exists():
            continue
        if any(candidate.glob("*.safetensors")) or any(candidate.glob("pytorch_model.bin*")):
            return candidate
    return None


def evaluate_output_cleanliness(
    model,
    tokenizer,
    raw_dataset,
    sample_limit: int,
    max_new_tokens: int,
) -> Optional[float]:
    """Check if model outputs are clean (no reasoning traces)."""
    if raw_dataset is None or len(raw_dataset) == 0:
        LOGGER.warning("Skipping clean-output check - validation split is empty.")
        return None
    
    total = min(len(raw_dataset), sample_limit)
    if total <= 0:
        return None
    
    eos_token = tokenizer.eos_token or ""
    
    # Patterns to detect reasoning leakage
    reasoning_patterns = [
        re.compile(r"(?i)\bthink\b"),
        re.compile(r"(?i)\breasoning\b"),
        re.compile(r"(?i)\blet me\b"),
        re.compile(r"(?i)\bfirst[,\s]"),
        re.compile(r"(?i)\bstep\s+\d+"),
        re.compile(r"(?i)\bhere is\b"),
        re.compile(r"(?i)\bfinal answer:"),
        re.compile(r"(?i)\bas an ai\b"),
        re.compile(r"(?i)\bi (?:am|cannot)\b"),
    ]
    
    device = model.device
    pad_token_id = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else tokenizer.eos_token_id
    
    compliant = 0
    model.eval()
    
    with torch.no_grad():
        for idx in range(total):
            messages = raw_dataset[idx]["messages"]
            # Only use system and user messages for generation
            prompt = tokenizer.apply_chat_template(messages[:-1], tokenize=False, add_generation_prompt=True)
            
            encoded = tokenizer(prompt, return_tensors="pt")
            encoded = {key: value.to(device) for key, value in encoded.items()}
            
            generated = model.generate(
                **encoded,
                max_new_tokens=max_new_tokens,
                do_sample=False,
                num_beams=1,
                pad_token_id=pad_token_id,
                eos_token_id=tokenizer.eos_token_id,
            )
            
            prompt_length = encoded["input_ids"].shape[1]
            completion_tokens = generated[0][prompt_length:]
            completion_text = tokenizer.decode(completion_tokens, skip_special_tokens=False)
            
            if eos_token:
                completion_text = completion_text.replace(eos_token, "")
            
            stripped = completion_text.strip()
            if not stripped:
                continue
            
            # Check for reasoning patterns
            has_reasoning = any(pattern.search(stripped) for pattern in reasoning_patterns)
            if not has_reasoning:
                compliant += 1
    
    return compliant / total if total > 0 else None


def main() -> None:
    """Main training function."""
    args = parse_args()
    configure_logging(args.log_level)
    
    # Load environment variables
    load_env_file(args.env_file)
    if args.env_file != Path(".env"):
        load_env_file(Path(".env"))
    
    # Configure W&B
    if args.disable_wandb and "wandb" in args.report_to:
        args.report_to = [target for target in args.report_to if target.lower() != "wandb"] or ["none"]
    
    if args.wandb_project:
        os.environ.setdefault("WANDB_PROJECT", args.wandb_project)
    if args.wandb_entity:
        os.environ.setdefault("WANDB_ENTITY", args.wandb_entity)
    if args.run_name:
        os.environ.setdefault("WANDB_RUN_NAME", args.run_name)
    
    # Check dataset files
    if not args.train_file.exists():
        raise FileNotFoundError(f"Train file not found: {args.train_file}")
    if not args.validation_file.exists():
        raise FileNotFoundError(f"Validation file not found: {args.validation_file}")
    
    os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
    
    # Load model and tokenizer
    cache_dir = args.cache_dir if isinstance(args.cache_dir, Path) else Path(args.cache_dir)
    local_snapshot = find_local_snapshot(args.model_name, cache_dir) if cache_dir.exists() else None
    model_identifier = local_snapshot.as_posix() if local_snapshot else args.model_name
    
    if local_snapshot:
        LOGGER.info("Using cached base model at %s", local_snapshot)
    
    tokenizer = AutoTokenizer.from_pretrained(
        model_identifier,
        cache_dir=None if local_snapshot else args.cache_dir,
        use_fast=True,
    )
    tokenizer.padding_side = "right"
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    
    # Add special tokens if needed
    added = ensure_special_tokens(tokenizer)
    if added:
        LOGGER.info("Added %d special tokens to tokenizer", added)
    
    dtype = resolve_dtype(args.bf16, args.fp16)
    model = AutoModelForCausalLM.from_pretrained(
        model_identifier,
        cache_dir=None if local_snapshot else args.cache_dir,
        torch_dtype=dtype,
        attn_implementation="sdpa",
    )
    
    if added:
        model.resize_token_embeddings(len(tokenizer))
    
    if args.gradient_checkpointing:
        model.gradient_checkpointing_enable()
        if hasattr(model, "enable_input_require_grads"):
            model.enable_input_require_grads()
    
    # Load and preprocess dataset
    dataset = load_dataset(
        "json",
        data_files={"train": str(args.train_file), "validation": str(args.validation_file)},
    )
    
    LOGGER.info("Loaded dataset with %d train / %d validation samples", len(dataset["train"]), len(dataset["validation"]))
    
    processed_train = preprocess_dataset(dataset["train"], tokenizer, args.max_seq_length)
    processed_val = preprocess_dataset(dataset["validation"], tokenizer, args.max_seq_length)
    raw_validation = dataset["validation"]
    
    # Data collator
    data_collator = DataCollatorForSeq2Seq(tokenizer=tokenizer, model=model, padding=True, pad_to_multiple_of=8)
    
    # Debug masking
    def log_mask_debug(split, name: str) -> None:
        if len(split) == 0:
            return
        sample = split[0]
        labels = sample["labels"]
        masked_prefix = sum(1 for val in labels if val == -100)
        first_supervised_idx = next((idx for idx, val in enumerate(labels) if val != -100), None)
        if first_supervised_idx is None:
            LOGGER.warning("%s first sample has all labels masked - check data alignment.", name)
            return
        supervised_preview = tokenizer.decode(sample["input_ids"][first_supervised_idx:first_supervised_idx + 8], skip_special_tokens=False)
        LOGGER.info(
            "%s masking debug: masked_prefix=%d total=%d first_supervised_token=%r",
            name,
            masked_prefix,
            len(labels),
            supervised_preview,
        )
    
    log_mask_debug(processed_train, "Train")
    log_mask_debug(processed_val, "Validation")
    
    # Training arguments
    training_args_kwargs = dict(
        output_dir=str(args.output_dir),
        overwrite_output_dir=True,
        eval_steps=args.eval_steps,
        save_strategy="steps",
        save_steps=args.save_steps,
        save_total_limit=3,
        learning_rate=args.learning_rate,
        per_device_train_batch_size=args.per_device_train_batch_size,
        per_device_eval_batch_size=args.per_device_eval_batch_size,
        gradient_accumulation_steps=args.gradient_accumulation_steps,
        num_train_epochs=args.num_train_epochs,
        warmup_ratio=args.warmup_ratio,
        weight_decay=args.weight_decay,
        max_grad_norm=args.max_grad_norm,
        label_smoothing_factor=args.label_smoothing_factor,
        logging_steps=args.logging_steps,
        report_to=args.report_to,
        seed=args.seed,
        bf16=args.bf16 or (not args.fp16 and torch.cuda.is_available() and torch.cuda.is_bf16_supported()),
        fp16=args.fp16,
        gradient_checkpointing=args.gradient_checkpointing,
        torch_compile=False,
        ddp_find_unused_parameters=False,
        remove_unused_columns=False,
        load_best_model_at_end=True,
        metric_for_best_model="eval_loss",
        greater_is_better=False,
    )
    
    if args.run_name:
        training_args_kwargs["run_name"] = args.run_name
    
    # Handle evaluation_strategy vs eval_strategy compatibility
    init_params = inspect.signature(TrainingArguments.__init__).parameters
    eval_key = "evaluation_strategy" if "evaluation_strategy" in init_params else "eval_strategy"
    training_args_kwargs[eval_key] = "steps"
    
    training_args = TrainingArguments(**training_args_kwargs)
    
    # Callbacks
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
        train_dataset=processed_train,
        eval_dataset=processed_val,
        tokenizer=tokenizer,
        data_collator=data_collator,
        callbacks=callbacks,
    )
    
    # Train model
    trainer.train()
    
    # Save model
    trainer.save_model(str(args.output_dir))
    tokenizer.save_pretrained(str(args.output_dir))
    
    # Evaluate output cleanliness
    format_rate = None
    if args.format_check_samples > 0:
        format_rate = evaluate_output_cleanliness(
            model=model,
            tokenizer=tokenizer,
            raw_dataset=raw_validation,
            sample_limit=args.format_check_samples,
            max_new_tokens=args.format_check_max_new_tokens,
        )
        if format_rate is not None:
            trainer.log({"eval/clean_output_rate": format_rate})
            LOGGER.info(
                "Clean-output compliance on %d samples: %.2f%%",
                min(len(raw_validation), args.format_check_samples),
                format_rate * 100.0,
            )
            if "wandb" in args.report_to and not args.disable_wandb:
                try:
                    import wandb
                    wandb.log({"eval/clean_output_rate": format_rate})
                except ImportError:
                    pass
    
    LOGGER.info("Training completed successfully!")


if __name__ == "__main__":
    main()