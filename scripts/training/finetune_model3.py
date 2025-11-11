#!/usr/bin/env python3
"""Fine-tune DeepSeek model3 entity extractor with full-parameter training."""
from __future__ import annotations

import argparse
import logging
import os
from pathlib import Path
from typing import Dict, List

import torch
from datasets import load_dataset
from dotenv import load_dotenv
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    DataCollatorForSeq2Seq,
    EarlyStoppingCallback,
    Trainer,
    TrainingArguments,
)

LOGGER = logging.getLogger("finetune_model3")


def configure_logging() -> None:
    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")


def load_env() -> None:
    project_root = Path(__file__).resolve().parents[2]
    load_dotenv(project_root / ".env", override=False)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--model-name",
        type=str,
        default="deepseek-ai/DeepSeek-R1-Distill-Qwen-1.5B",
        help="Base model name or local path.",
    )
    parser.add_argument(
        "--base-cache-dir",
        type=Path,
        default=Path("models/base"),
        help="Directory to cache the base model.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("models/finetuned/deepseek-r1-1p5b-model3"),
        help="Directory to store the fine-tuned checkpoints.",
    )
    parser.add_argument(
        "--train-file",
        type=Path,
        default=Path("datasets/model3_train.jsonl"),
        help="Training JSONL file produced by build_finetune_datasets.py.",
    )
    parser.add_argument(
        "--eval-file",
        type=Path,
        default=Path("datasets/model3_val.jsonl"),
        help="Validation JSONL file produced by build_finetune_datasets.py.",
    )
    parser.add_argument("--max-seq-length", type=int, default=1536, help="Maximum sequence length.")
    parser.add_argument("--per-device-train-batch-size", type=int, default=1)
    parser.add_argument("--per-device-eval-batch-size", type=int, default=1)
    parser.add_argument("--gradient-accumulation-steps", type=int, default=8)
    parser.add_argument("--learning-rate", type=float, default=1.5e-5)
    parser.add_argument("--num-train-epochs", type=float, default=60.0)
    parser.add_argument("--weight-decay", type=float, default=0.05)
    parser.add_argument("--warmup-ratio", type=float, default=0.05)
    parser.add_argument("--logging-steps", type=int, default=25)
    parser.add_argument("--eval-steps", type=int, default=200)
    parser.add_argument("--save-steps", type=int, default=200)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--bf16", action="store_true", help="Force bfloat16 training.")
    parser.add_argument("--fp16", action="store_true", help="Force float16 training.")
    parser.add_argument(
        "--gradient-checkpointing",
        action="store_true",
        help="Enable gradient checkpointing to reduce memory usage.",
    )
    parser.add_argument("--wandb-project", type=str, default="deepseek-model3", help="Weights & Biases project name.")
    parser.add_argument("--early-stopping-patience", type=int, default=6, help="Early stopping patience (in eval steps).")
    parser.add_argument(
        "--early-stopping-threshold",
        type=float,
        default=0.0,
        help="Minimum improvement for early stopping.",
    )
    return parser.parse_args()


def ensure_directory(path: Path) -> None:
    path.mkdir(parents=True, exist_ok=True)


def load_tokenizer(model_name: str, cache_dir: Path):
    cache_path = cache_dir / model_name.replace("/", "--")
    ensure_directory(cache_path)
    tokenizer = AutoTokenizer.from_pretrained(model_name, cache_dir=cache_path, use_fast=True, padding_side="right")
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    return tokenizer, cache_path


def preprocess_batch(
    examples: Dict[str, List],
    tokenizer: AutoTokenizer,
    max_length: int,
) -> Dict[str, List[List[int]]]:
    prompts: List[str] = []
    for messages in examples["messages"]:
        prompt = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=False)
        prompts.append(prompt)
    tokenized = tokenizer(
        prompts,
        truncation=True,
        padding=False,
        max_length=max_length,
        add_special_tokens=True,
    )
    tokenized["labels"] = tokenized["input_ids"].copy()
    return tokenized


def resolve_dtype(force_bf16: bool, force_fp16: bool) -> torch.dtype:
    if force_bf16:
        return torch.bfloat16
    if force_fp16:
        return torch.float16
    if torch.cuda.is_available():
        is_bf16_supported = getattr(torch.cuda, "is_bf16_supported", lambda: False)
        return torch.bfloat16 if is_bf16_supported() else torch.float16
    return torch.float32


def build_training_arguments(training_args_kwargs: Dict) -> TrainingArguments:
    # Maintain compatibility across transformers releases.
    param_names = set(TrainingArguments.__init__.__code__.co_varnames)
    if "evaluation_strategy" not in param_names and "eval_strategy" in param_names:
        training_args_kwargs["eval_strategy"] = training_args_kwargs.pop("evaluation_strategy")
    if "save_strategy" not in param_names:
        training_args_kwargs.pop("save_strategy", None)
    if "logging_strategy" in param_names:
        training_args_kwargs["logging_strategy"] = "steps"
    return TrainingArguments(**training_args_kwargs)


def main() -> None:
    configure_logging()
    load_env()
    args = parse_args()

    if not args.train_file.exists():
        raise FileNotFoundError(f"Train file not found: {args.train_file}")
    if not args.eval_file.exists():
        raise FileNotFoundError(f"Eval file not found: {args.eval_file}")

    os.environ.setdefault("WANDB_PROJECT", args.wandb_project)

    tokenizer, model_cache_dir = load_tokenizer(args.model_name, args.base_cache_dir)

    dtype = resolve_dtype(args.bf16, args.fp16)
    model = AutoModelForCausalLM.from_pretrained(
        args.model_name,
        cache_dir=model_cache_dir,
        torch_dtype=dtype,
        attn_implementation="sdpa",
    )

    if args.gradient_checkpointing:
        model.gradient_checkpointing_enable()
        if hasattr(model, "enable_input_require_grads"):
            model.enable_input_require_grads()

    if tokenizer.pad_token_id is not None and model.config.pad_token_id is None:
        model.config.pad_token_id = tokenizer.pad_token_id

    dataset = load_dataset(
        "json",
        data_files={"train": str(args.train_file), "validation": str(args.eval_file)},
    )

    if "messages" not in dataset["train"].column_names:
        raise ValueError("Dataset must contain a 'messages' column.")

    processed = dataset.map(
        lambda batch: preprocess_batch(batch, tokenizer, args.max_seq_length),
        batched=True,
        remove_columns=dataset["train"].column_names,
        desc="Tokenizing datasets",
    )

    data_collator = DataCollatorForSeq2Seq(
        tokenizer=tokenizer,
        model=model,
        padding=True,
        pad_to_multiple_of=8,
    )

    ensure_directory(args.output_dir)

    cuda_bf16 = torch.cuda.is_available() and getattr(torch.cuda, "is_bf16_supported", lambda: False)()
    training_args_kwargs: Dict[str, object] = {
        "output_dir": str(args.output_dir),
        "overwrite_output_dir": True,
        "evaluation_strategy": "steps",
        "eval_steps": args.eval_steps,
        "save_strategy": "steps",
        "save_steps": args.save_steps,
        "save_total_limit": 3,
        "learning_rate": args.learning_rate,
        "per_device_train_batch_size": args.per_device_train_batch_size,
        "per_device_eval_batch_size": args.per_device_eval_batch_size,
        "gradient_accumulation_steps": args.gradient_accumulation_steps,
        "num_train_epochs": args.num_train_epochs,
        "warmup_ratio": args.warmup_ratio,
        "weight_decay": args.weight_decay,
        "logging_steps": args.logging_steps,
        "report_to": ["wandb"],
        "seed": args.seed,
        "bf16": args.bf16 or (not args.fp16 and cuda_bf16),
        "fp16": args.fp16,
        "gradient_checkpointing": args.gradient_checkpointing,
        "torch_compile": False,
        "ddp_find_unused_parameters": False,
        "remove_unused_columns": False,
        "load_best_model_at_end": True,
        "metric_for_best_model": "eval_loss",
        "greater_is_better": False,
    }

    training_args = build_training_arguments(training_args_kwargs)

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
