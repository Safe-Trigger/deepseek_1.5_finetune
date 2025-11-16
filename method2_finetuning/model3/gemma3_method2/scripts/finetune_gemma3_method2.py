#!/usr/bin/env python3
"""Fine-tune Gemma-3-1B for Method 2 / Model 3 anonymization JSON extraction."""
from __future__ import annotations

import argparse
import logging
import os
from pathlib import Path
from typing import Dict, List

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

LOGGER = logging.getLogger("finetune_gemma3_method2")

DEFAULT_TRAIN_FILE = Path("method2_finetuning/model3/gemma3_method2/datasets/gemma3_method2_train.jsonl")
DEFAULT_VAL_FILE = Path("method2_finetuning/model3/gemma3_method2/datasets/gemma3_method2_val.jsonl")
DEFAULT_OUTPUT_DIR = Path("models/finetuned/gemma3_method2_model3")
DEFAULT_CACHE_DIR = Path("models/base")


def configure_logging(level: str) -> None:
    logging.basicConfig(level=getattr(logging, level.upper(), logging.INFO), format="%(levelname)s: %(message)s")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-name", type=str, default="google/gemma-3-1b-it", help="Base Gemma3 model name/path")
    parser.add_argument("--cache-dir", type=Path, default=DEFAULT_CACHE_DIR, help="Cache directory for base model")
    parser.add_argument("--train-file", type=Path, default=DEFAULT_TRAIN_FILE, help="Training JSONL file")
    parser.add_argument("--eval-file", type=Path, default=DEFAULT_VAL_FILE, help="Validation JSONL file")
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR, help="Directory for checkpoints")

    parser.add_argument("--max-seq-length", type=int, default=1536)
    parser.add_argument("--per-device-train-batch-size", type=int, default=4)
    parser.add_argument("--per-device-eval-batch-size", type=int, default=4)
    parser.add_argument("--gradient-accumulation-steps", type=int, default=4)
    parser.add_argument("--learning-rate", type=float, default=2e-5)
    parser.add_argument("--weight-decay", type=float, default=0.01)
    parser.add_argument("--num-train-epochs", type=float, default=15.0)
    parser.add_argument("--warmup-ratio", type=float, default=0.03)
    parser.add_argument("--max-grad-norm", type=float, default=1.0)

    parser.add_argument("--logging-steps", type=int, default=100)
    parser.add_argument("--eval-steps", type=int, default=200)
    parser.add_argument("--save-steps", type=int, default=200)
    parser.add_argument("--save-total-limit", type=int, default=3)
    parser.add_argument("--seed", type=int, default=42)

    parser.add_argument("--bf16", action="store_true", help="Use bfloat16")
    parser.add_argument("--fp16", action="store_true", help="Use float16")
    parser.add_argument("--gradient-checkpointing", action="store_true")

    parser.add_argument("--wandb-project", type=str, default="gemma3-method2-model3", help="Weights & Biases project")
    parser.add_argument("--wandb-entity", type=str, default=None, help="Weights & Biases entity/team")
    parser.add_argument("--disable-wandb", action="store_true", help="Disable W&B logging")

    parser.add_argument("--early-stopping-patience", type=int, default=3)
    parser.add_argument("--early-stopping-threshold", type=float, default=0.01)

    parser.add_argument("--log-level", type=str, default="INFO", choices=["DEBUG", "INFO", "WARNING", "ERROR"])
    return parser.parse_args()


def resolve_dtype(force_bf16: bool, force_fp16: bool) -> torch.dtype:
    if force_bf16:
        return torch.bfloat16
    if force_fp16:
        return torch.float16
    if torch.cuda.is_available():
        supports_bf16 = getattr(torch.cuda, "is_bf16_supported", lambda: False)()
        return torch.bfloat16 if supports_bf16 else torch.float16
    return torch.float32


def tokenize_sample(tokenizer, messages: List[Dict[str, str]], max_length: int) -> Dict[str, List[int]]:
    conversation = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=False)
    tokenized = tokenizer(conversation, truncation=True, max_length=max_length, padding=False, add_special_tokens=True)

    prompt_messages = messages[:-1]
    prompt_text = tokenizer.apply_chat_template(prompt_messages, tokenize=False, add_generation_prompt=True)
    prompt_tokens = tokenizer(prompt_text, truncation=True, max_length=max_length, padding=False, add_special_tokens=True)
    prompt_length = len(prompt_tokens["input_ids"])

    labels = tokenized["input_ids"].copy()
    for idx in range(min(prompt_length, len(labels))):
        labels[idx] = -100
    tokenized["labels"] = labels
    return tokenized


def preprocess_dataset(dataset, tokenizer, max_length: int):
    def _tokenize(batch):
        return tokenize_sample(tokenizer, batch["messages"], max_length)

    return dataset.map(_tokenize, remove_columns=dataset.column_names)


def build_training_arguments(training_kwargs: Dict[str, object]) -> TrainingArguments:
    """Shim TrainingArguments kwargs for backwards-compatible field names."""

    param_names = set(TrainingArguments.__init__.__code__.co_varnames)

    eval_value = training_kwargs.pop("evaluation_strategy", None)
    if "evaluation_strategy" in param_names:
        if eval_value is not None:
            training_kwargs["evaluation_strategy"] = eval_value
    elif eval_value is not None and "eval_strategy" in param_names:
        training_kwargs["eval_strategy"] = eval_value

    save_value = training_kwargs.pop("save_strategy", None)
    if "save_strategy" in param_names:
        if save_value is not None:
            training_kwargs["save_strategy"] = save_value

    logging_value = training_kwargs.pop("logging_strategy", None)
    if "logging_strategy" in param_names:
        training_kwargs["logging_strategy"] = logging_value or "steps"

    return TrainingArguments(**training_kwargs)


def main() -> None:
    args = parse_args()
    configure_logging(args.log_level)

    if not args.train_file.exists():
        raise FileNotFoundError(f"Train file not found: {args.train_file}")
    if not args.eval_file.exists():
        raise FileNotFoundError(f"Eval file not found: {args.eval_file}")

    if not args.disable_wandb:
        os.environ.setdefault("WANDB_PROJECT", args.wandb_project)
        if args.wandb_entity:
            os.environ.setdefault("WANDB_ENTITY", args.wandb_entity)

    tokenizer = AutoTokenizer.from_pretrained(
        args.model_name,
        cache_dir=args.cache_dir,
        use_fast=True,
        trust_remote_code=True,
    )
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    dtype = resolve_dtype(args.bf16, args.fp16)
    model = AutoModelForCausalLM.from_pretrained(
        args.model_name,
        cache_dir=args.cache_dir,
        torch_dtype=dtype,
        trust_remote_code=True,
        attn_implementation="sdpa",
        low_cpu_mem_usage=True,
    )

    if tokenizer.pad_token_id is not None and model.config.pad_token_id is None:
        model.config.pad_token_id = tokenizer.pad_token_id

    if args.gradient_checkpointing:
        model.gradient_checkpointing_enable()
        if hasattr(model, "enable_input_require_grads"):
            model.enable_input_require_grads()

    dataset = load_dataset(
        "json",
        data_files={"train": str(args.train_file), "validation": str(args.eval_file)},
    )

    def _map_fn(batch):
        return tokenize_sample(tokenizer, batch["messages"], args.max_seq_length)

    processed = dataset.map(
        _map_fn,
        batched=False,
        remove_columns=dataset["train"].column_names,
        desc="Tokenizing dataset",
    )

    data_collator = DataCollatorForSeq2Seq(
        tokenizer=tokenizer,
        model=model,
        padding=True,
        pad_to_multiple_of=8,
    )

    bf16_flag = args.bf16 or (dtype == torch.bfloat16 and not args.fp16)
    fp16_flag = args.fp16 or (dtype == torch.float16 and not args.bf16)
    training_kwargs: Dict[str, object] = {
        "output_dir": str(args.output_dir),
        "overwrite_output_dir": True,
        "evaluation_strategy": "steps",
        "eval_steps": args.eval_steps,
        "save_strategy": "steps",
        "save_steps": args.save_steps,
        "save_total_limit": args.save_total_limit,
        "learning_rate": args.learning_rate,
        "per_device_train_batch_size": args.per_device_train_batch_size,
        "per_device_eval_batch_size": args.per_device_eval_batch_size,
        "gradient_accumulation_steps": args.gradient_accumulation_steps,
        "num_train_epochs": args.num_train_epochs,
        "warmup_ratio": args.warmup_ratio,
        "weight_decay": args.weight_decay,
        "max_grad_norm": args.max_grad_norm,
        "logging_steps": args.logging_steps,
        "seed": args.seed,
        "bf16": bf16_flag,
        "fp16": fp16_flag,
        "gradient_checkpointing": args.gradient_checkpointing,
        "torch_compile": False,
        "ddp_find_unused_parameters": False,
        "remove_unused_columns": False,
        "report_to": [] if args.disable_wandb else ["wandb"],
        "load_best_model_at_end": True,
        "metric_for_best_model": "eval_loss",
        "greater_is_better": False,
    }

    training_args = build_training_arguments(training_kwargs)

    callbacks = []
    if args.early_stopping_patience > 0:
        callbacks.append(
            EarlyStoppingCallback(
                early_stopping_patience=args.early_stopping_patience,
                early_stopping_threshold=args.early_stopping_threshold,
            )
        )

    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=processed["train"],
        eval_dataset=processed["validation"],
        tokenizer=tokenizer,
        data_collator=data_collator,
        callbacks=callbacks,
    )

    trainer.train()
    trainer.save_model(str(args.output_dir))
    tokenizer.save_pretrained(str(args.output_dir))


if __name__ == "__main__":
    main()
