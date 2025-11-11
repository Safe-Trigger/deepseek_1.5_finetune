import argparse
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

from dotenv import load_dotenv


# Load secrets from project .env if present so wandb picks up the API key when launching from Python.
load_dotenv(dotenv_path=Path(__file__).resolve().parents[2] / ".env", override=False)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Full fine-tuning for chat-style JSONL datasets.")
    parser.add_argument("--model-name", type=str, required=True, help="HF repo id or local path for the base model.")
    parser.add_argument("--base-model-dir", type=str, default="models/base", help="Directory to cache/download the base model.")
    parser.add_argument("--output-dir", type=str, default="models/finetuned/deepseek-r1-1p5b", help="Directory to save the fine-tuned model.")
    parser.add_argument("--train-file", type=str, default="data/train.jsonl", help="Path to the training JSONL file.")
    parser.add_argument("--eval-file", type=str, default="data/val.jsonl", help="Path to the validation JSONL file.")
    parser.add_argument("--max-seq-length", type=int, default=2048, help="Maximum sequence length for training examples.")
    parser.add_argument("--per-device-train-batch-size", type=int, default=2, help="Per-device batch size for training.")
    parser.add_argument("--per-device-eval-batch-size", type=int, default=2, help="Per-device batch size for evaluation.")
    parser.add_argument("--gradient-accumulation-steps", type=int, default=4, help="Steps to accumulate gradients.")
    parser.add_argument("--learning-rate", type=float, default=2e-5, help="Initial learning rate.")
    parser.add_argument("--num-train-epochs", type=float, default=3.0, help="Total number of training epochs.")
    parser.add_argument("--weight-decay", type=float, default=0.1, help="Weight decay.")
    parser.add_argument("--warmup-ratio", type=float, default=0.03, help="Warmup ratio for LR schedule.")
    parser.add_argument("--logging-steps", type=int, default=25, help="Logging frequency in steps.")
    parser.add_argument("--save-steps", type=int, default=500, help="Save checkpoint frequency in steps.")
    parser.add_argument("--eval-steps", type=int, default=500, help="Eval frequency in steps.")
    parser.add_argument("--bf16", action="store_true", help="Force bfloat16 training when supported.")
    parser.add_argument("--fp16", action="store_true", help="Force float16 training.")
    parser.add_argument("--gradient-checkpointing", action="store_true", help="Enable gradient checkpointing to save memory.")
    parser.add_argument("--push-to-hub", action="store_true", help="Push the fine-tuned model to the Hugging Face Hub.")
    parser.add_argument("--hub-model-id", type=str, default=None, help="Model id to use when pushing to the hub.")
    parser.add_argument("--hub-private", action="store_true", help="Create the repo as private when pushing to hub.")
    parser.add_argument("--report-to", type=str, default="wandb", help="Logging integration, defaults to Weights & Biases.")
    parser.add_argument("--seed", type=int, default=42, help="Random seed.")
    parser.add_argument("--early-stopping-patience", type=int, default=0, help="Early stopping patience (0=disabled).")
    parser.add_argument("--early-stopping-threshold", type=float, default=0.0, help="Minimum improvement for early stopping.")
    return parser.parse_args()


def ensure_directory(path: str) -> None:
    os.makedirs(path, exist_ok=True)


def load_tokenizer(model_name: str, base_model_dir: str):
    local_model_path = os.path.join(base_model_dir, model_name.replace("/", "--"))
    ensure_directory(local_model_path)
    tokenizer = AutoTokenizer.from_pretrained(
        model_name,
        cache_dir=local_model_path,
        use_fast=True,
        padding_side="right",
    )
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    return tokenizer, local_model_path


def preprocess_function(examples: Dict[str, List], tokenizer, max_length: int) -> Dict[str, List[List[int]]]:
    chat_templates = []
    for messages in examples["messages"]:
        chat_prompt = tokenizer.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=False,
        )
        chat_templates.append(chat_prompt)
    tokenized = tokenizer(
        chat_templates,
        truncation=True,
        padding=False,  # Don't pad here; collator will handle it
        max_length=max_length,
        add_special_tokens=True,
    )
    # Copy input_ids to labels for causal LM training
    tokenized["labels"] = tokenized["input_ids"].copy()
    return tokenized


def main() -> None:
    args = parse_args()
    torch.manual_seed(args.seed)

    tokenizer, tokenizer_cache_dir = load_tokenizer(args.model_name, args.base_model_dir)

    if args.bf16:
        torch_dtype = torch.bfloat16
    elif args.fp16:
        torch_dtype = torch.float16
    else:
        if torch.cuda.is_available():
            torch_dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
        else:
            torch_dtype = torch.float32

    model = AutoModelForCausalLM.from_pretrained(
        args.model_name,
        cache_dir=tokenizer_cache_dir,
        torch_dtype=torch_dtype,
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
        data_files={
            "train": args.train_file,
            "validation": args.eval_file,
        },
    )

    column_names = dataset["train"].column_names
    if "messages" not in column_names:
        raise ValueError("Expected 'messages' field in the dataset JSONL.")

    preprocess = lambda batch: preprocess_function(batch, tokenizer, args.max_seq_length)
    processed_datasets = dataset.map(
        preprocess,
        batched=True,
        remove_columns=column_names,
        desc="Tokenizing dataset",
    )

    data_collator = DataCollatorForSeq2Seq(
        tokenizer=tokenizer,
        model=model,
        padding=True,
        pad_to_multiple_of=8,  # Efficient for GPU
    )

    ensure_directory(args.output_dir)

    training_args = TrainingArguments(
        output_dir=args.output_dir,
        overwrite_output_dir=True,
        eval_strategy="steps",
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
        max_grad_norm=1.0,
        logging_steps=args.logging_steps,
        report_to=args.report_to.split(",") if args.report_to else None,
        bf16=args.bf16 or (torch.cuda.is_available() and torch.cuda.is_bf16_supported() and not args.fp16),
        fp16=args.fp16,
        gradient_checkpointing=args.gradient_checkpointing,
        torch_compile=False,
        ddp_find_unused_parameters=False,
        remove_unused_columns=False,
        load_best_model_at_end=True if args.early_stopping_patience > 0 else False,
        metric_for_best_model="loss",
    )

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
        train_dataset=processed_datasets["train"],
        eval_dataset=processed_datasets["validation"],
        tokenizer=tokenizer,
        data_collator=data_collator,
        callbacks=callbacks,
    )

    trainer.train()

    trainer.save_model(args.output_dir)
    tokenizer.save_pretrained(args.output_dir)

    if args.push_to_hub:
        if args.hub_model_id is None:
            raise ValueError("--hub-model-id must be provided when --push-to-hub is set.")
        trainer.push_to_hub(repo_id=args.hub_model_id, private=args.hub_private)


if __name__ == "__main__":
    main()
