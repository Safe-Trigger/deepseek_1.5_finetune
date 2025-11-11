#!/usr/bin/env python3
"""Fine-tune DeepSeek model1 classifier with full-parameter training."""
from __future__ import annotations

import argparse
import logging
import math
import os
import re
import shutil
from pathlib import Path
from typing import Dict, List

import numpy as np
import torch
from datasets import load_dataset
from dotenv import load_dotenv
from transformers import AutoModelForCausalLM, AutoTokenizer, DataCollatorForSeq2Seq, Trainer, TrainingArguments
from sklearn.metrics import accuracy_score, precision_recall_fscore_support

LOGGER = logging.getLogger("finetune_model1")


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
        default=Path("models/finetuned/deepseek-r1-1p5b-model1"),
        help="Directory to store the fine-tuned checkpoints.",
    )
    parser.add_argument(
        "--train-file",
        type=Path,
        default=Path("datasets/model1_train.jsonl"),
        help="Training JSONL file produced by build_finetune_datasets.py.",
    )
    parser.add_argument(
        "--eval-file",
        type=Path,
        default=Path("datasets/model1_val.jsonl"),
        help="Validation JSONL file produced by build_finetune_datasets.py.",
    )
    parser.add_argument("--max-seq-length", type=int, default=1024, help="Maximum sequence length.")
    parser.add_argument("--per-device-train-batch-size", type=int, default=4)
    parser.add_argument("--per-device-eval-batch-size", type=int, default=2)
    parser.add_argument("--gradient-accumulation-steps", type=int, default=2)
    parser.add_argument(
        "--eval-accumulation-steps",
        type=int,
        default=2,
        help="Number of evaluation steps to accumulate predictions on GPU before transferring to CPU.",
    )
    parser.add_argument("--learning-rate", type=float, default=2e-6)
    parser.add_argument(
        "--num-train-epochs",
        type=float,
        default=50.0,
        help="Target number of training epochs (will be clamped by --max-train-epochs).",
    )
    parser.add_argument(
        "--max-train-epochs",
        type=float,
        default=100.0,
        help="Hard ceiling on the number of epochs; `--num-train-epochs` will be clamped to this value.",
    )
    parser.add_argument(
        "--max-steps",
        type=int,
        default=-1,
        help="Optional hard cap on optimizer steps. Set to -1 (default) to let epochs control training length.",
    )
    parser.add_argument("--max-grad-norm", type=float, default=1.0)
    parser.add_argument("--weight-decay", type=float, default=0.05)
    parser.add_argument("--warmup-ratio", type=float, default=0.05)
    parser.add_argument("--label-smoothing-factor", type=float, default=0.1)
    parser.add_argument("--logging-steps", type=int, default=10)
    parser.add_argument("--eval-steps", type=int, default=100)
    parser.add_argument("--save-steps", type=int, default=100)
    parser.add_argument(
        "--best-checkpoint-subdir",
        type=str,
        default="best-checkpoint",
        help="If set, copy the best checkpoint into this subdirectory under the output dir when training finishes.",
    )
    parser.add_argument(
        "--lr-scheduler-type",
        type=str,
        default="cosine_with_restarts",
        choices=[
            "linear",
            "cosine",
            "cosine_with_restarts",
            "polynomial",
            "constant",
            "constant_with_warmup",
        ],
        help="Learning rate scheduler passed to the Trainer.",
    )
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--bf16", action="store_true", help="Force bfloat16 training.")
    parser.add_argument("--fp16", action="store_true", help="Force float16 training.")
    parser.add_argument(
        "--gradient-checkpointing",
        action="store_true",
        help="Enable gradient checkpointing to reduce memory usage.",
    )
    parser.add_argument("--wandb-project", type=str, default="deepseek-model1", help="Weights & Biases project name.")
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


ASSISTANT_TOKEN = "<｜Assistant｜>"
LABEL_PATTERN = re.compile(r"\b(yes|no)\b", re.IGNORECASE)


def get_assistant_token_id(tokenizer: AutoTokenizer) -> int | None:
    token_ids = tokenizer.convert_tokens_to_ids([ASSISTANT_TOKEN])
    if token_ids and token_ids[0] is not None:
        return token_ids[0]
    return None


def preprocess_batch(
    examples: Dict[str, List],
    tokenizer: AutoTokenizer,
    max_length: int,
    assistant_token_id: int | None,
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

    labels: List[List[int]] = []
    for input_ids in tokenized["input_ids"]:
        label_ids = input_ids.copy()
        if assistant_token_id is not None and assistant_token_id in label_ids:
            first_assistant_idx = label_ids.index(assistant_token_id)
            for idx in range(first_assistant_idx + 1):
                label_ids[idx] = -100
        else:
            label_ids = [-100] * len(label_ids)
        labels.append(label_ids)

    tokenized["labels"] = labels
    return tokenized


def normalise_label(text: str) -> str:
    cleaned = (text or "").strip()
    match = LABEL_PATTERN.search(cleaned)
    if match:
        return "Yes" if match.group(1).lower() == "yes" else "No"

    lowered = cleaned.lower()
    if lowered.startswith("yes"):
        return "Yes"
    if lowered.startswith("no"):
        return "No"
    if "yes" in lowered and "no" not in lowered:
        return "Yes"
    if "no" in lowered and "yes" not in lowered:
        return "No"
    return "No"


def build_label_token_map(tokenizer: AutoTokenizer, assistant_token_id: int | None) -> Dict[int, str]:
    if assistant_token_id is None:
        return {}
    mapping: Dict[int, str] = {}
    user_stub = "Does the following text require anonymization?\n\nText: placeholder"
    for label in ("Yes", "No"):
        sample_messages = [
            {"role": "user", "content": user_stub},
            {"role": "assistant", "content": label},
        ]
        tokens = tokenizer.apply_chat_template(
            sample_messages,
            tokenize=True,
            add_generation_prompt=False,
            return_tensors="pt",
        )[0].tolist()
        try:
            assistant_idx = tokens.index(assistant_token_id)
        except ValueError:
            continue
        if assistant_idx + 1 < len(tokens):
            mapping[tokens[assistant_idx + 1]] = label
    return mapping


def make_preprocess_logits_for_metrics(label_token_ids: List[int]):
    label_token_ids_tensor = torch.tensor(label_token_ids, dtype=torch.long)

    def _preprocess_logits_for_metrics(logits, labels):
        if isinstance(logits, tuple):
            logits = logits[0]
        if labels is None or not label_token_ids:
            return logits

        mask = labels != -100
        mask_any = mask.any(dim=-1)
        if mask_any.any():
            first_positions = mask.float().argmax(dim=-1)
        else:
            first_positions = torch.zeros(labels.size(0), dtype=torch.long, device=labels.device)

        batch_indices = torch.arange(logits.size(0), device=logits.device)
        gathered = logits[batch_indices, first_positions]
        selected = gathered[:, label_token_ids_tensor.to(logits.device)]
        selected = torch.where(mask_any.unsqueeze(-1), selected, torch.zeros_like(selected))
        return selected

    return _preprocess_logits_for_metrics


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
    # Keep compatibility with multiple transformers releases.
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

    effective_num_epochs = min(args.num_train_epochs, args.max_train_epochs)
    if effective_num_epochs < args.num_train_epochs:
        LOGGER.warning(
            "Requested %.2f epochs exceeds max-train-epochs %.2f; clamping to %.2f.",
            args.num_train_epochs,
            args.max_train_epochs,
            effective_num_epochs,
        )
    elif effective_num_epochs <= 0:
        raise ValueError("The effective number of epochs must be positive. Adjust --num-train-epochs or --max-train-epochs.")

    args.num_train_epochs = effective_num_epochs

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

    num_train_examples = len(dataset["train"])
    num_eval_examples = len(dataset["validation"])
    LOGGER.info(
        "Loaded dataset with %d train and %d validation samples.",
        num_train_examples,
        num_eval_examples,
    )

    world_size = int(os.environ.get("WORLD_SIZE", "1"))
    effective_batch_size = args.per_device_train_batch_size * args.gradient_accumulation_steps * max(world_size, 1)
    if effective_batch_size <= 0:
        raise ValueError("Effective batch size must be positive. Check batch and accumulation settings.")
    steps_per_epoch = math.ceil(num_train_examples / effective_batch_size)
    LOGGER.info(
        "Approx effective batch size: %d samples per optimization step; ~%d steps/epoch.",
        effective_batch_size,
        steps_per_epoch,
    )
    if args.max_steps and args.max_steps > 0:
        LOGGER.info(
            "max_steps=%d (≈%.2f epochs with current settings).",
            args.max_steps,
            args.max_steps / steps_per_epoch,
        )

    assistant_token_id = get_assistant_token_id(tokenizer)
    label_token_map = build_label_token_map(tokenizer, assistant_token_id)
    label_token_ids = list(label_token_map.keys())

    processed = dataset.map(
        lambda batch: preprocess_batch(batch, tokenizer, args.max_seq_length, assistant_token_id),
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
    "eval_accumulation_steps": args.eval_accumulation_steps,
        "num_train_epochs": args.num_train_epochs,
    "max_steps": args.max_steps if args.max_steps and args.max_steps > 0 else -1,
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
        "metric_for_best_model": "eval_f1",
        "greater_is_better": True,
        "max_grad_norm": args.max_grad_norm,
        "label_smoothing_factor": args.label_smoothing_factor,
        "lr_scheduler_type": args.lr_scheduler_type,
    }

    training_args = build_training_arguments(training_args_kwargs)

    label_index_to_token = label_token_ids
    def compute_metrics(eval_preds):
        logits, labels = eval_preds
        if logits.ndim == 1:
            logits = logits[:, None]

        use_reduced_logits = bool(label_index_to_token) and logits.ndim == 2
        pred_indices = np.argmax(logits, axis=-1)

        decoded_preds: List[str] = []
        decoded_labels: List[str] = []
        for sample_idx, label_row in enumerate(labels):
            label_positions = np.where(label_row != -100)[0]
            if label_positions.size == 0:
                continue

            true_token = int(label_row[label_positions[0]])
            true_label = label_token_map.get(true_token)
            if true_label is None:
                true_label = normalise_label(tokenizer.decode([true_token]))

            if use_reduced_logits:
                pred_index = int(pred_indices[sample_idx])
                if 0 <= pred_index < len(label_index_to_token):
                    pred_token = label_index_to_token[pred_index]
                else:
                    pred_token = None
            else:
                pred_row = pred_indices[sample_idx]
                pred_token = int(pred_row[label_positions[0]]) if pred_row.ndim > 0 else int(pred_row)

            if pred_token is not None:
                pred_label = label_token_map.get(pred_token)
                if pred_label is None:
                    pred_label = normalise_label(tokenizer.decode([pred_token]))
            else:
                pred_label = "No"

            decoded_preds.append(pred_label)
            decoded_labels.append(true_label)

        if not decoded_labels:
            return {
                "eval_accuracy": 0.0,
                "eval_precision": 0.0,
                "eval_recall": 0.0,
                "eval_f1": 0.0,
            }

        precision, recall, f1, _ = precision_recall_fscore_support(
            decoded_labels,
            decoded_preds,
            labels=["Yes", "No"],
            average="binary",
            pos_label="Yes",
            zero_division=0,
        )
        accuracy = accuracy_score(decoded_labels, decoded_preds)

        return {
            "eval_accuracy": accuracy,
            "eval_precision": precision,
            "eval_recall": recall,
            "eval_f1": f1,
        }

    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=processed["train"],
        eval_dataset=processed["validation"],
        tokenizer=tokenizer,
        data_collator=data_collator,
        compute_metrics=compute_metrics,
        preprocess_logits_for_metrics=make_preprocess_logits_for_metrics(label_token_ids),
    )

    train_result = trainer.train()
    trainer.log_metrics("train", train_result.metrics)
    trainer.save_metrics("train", train_result.metrics)

    eval_metrics = trainer.evaluate()
    trainer.log_metrics("eval", eval_metrics)
    trainer.save_metrics("eval", eval_metrics)

    if trainer.state.best_metric is not None:
        LOGGER.info(
            "Best %s=%.4f captured at step %s (%s).",
            training_args.metric_for_best_model,
            trainer.state.best_metric,
            trainer.state.best_global_step,
            trainer.state.best_model_checkpoint,
        )

    trainer.save_model(str(args.output_dir))
    tokenizer.save_pretrained(str(args.output_dir))

    if trainer.state.best_model_checkpoint and args.best_checkpoint_subdir:
        best_checkpoint_path = Path(trainer.state.best_model_checkpoint)
        if best_checkpoint_path.exists():
            destination = Path(args.output_dir) / args.best_checkpoint_subdir
            if destination.exists():
                shutil.rmtree(destination)
            LOGGER.info("Exporting best checkpoint from %s to %s", best_checkpoint_path, destination)
            shutil.copytree(best_checkpoint_path, destination)


if __name__ == "__main__":
    main()
