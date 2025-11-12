#!/usr/bin/env python3
"""Full-parameter SFT for Method 2 Model 2 using single-output anonymization dataset."""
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

PROJECT_ROOT = Path(__file__).resolve().parents[3]
DEFAULT_DATASET_DIR = Path(__file__).resolve().parents[1] / "datasets"
DEFAULT_TRAIN_FILE = DEFAULT_DATASET_DIR / "method2_train.jsonl"
DEFAULT_VAL_FILE = DEFAULT_DATASET_DIR / "method2_val.jsonl"
if str(PROJECT_ROOT) not in sys.path:
    sys.path.append(str(PROJECT_ROOT))

from method2_finetuning.common.constants import SPECIAL_TOKENS

LOGGER = logging.getLogger("method2_train_model2")


def load_env_file(path: Path) -> None:
    """Populate ``os.environ`` using simple KEY=VALUE pairs inside ``path``."""

    if not path:
        return
    expanded = path.expanduser()
    if not expanded.exists():
        return

    try:
        for raw_line in expanded.read_text(encoding="utf-8").splitlines():
            line = raw_line.strip()
            if not line or line.startswith("#") or "=" not in line:
                continue
            key, value = line.split("=", 1)
            key = key.strip()
            if not key:
                continue
            os.environ.setdefault(key, value.strip())
    except OSError as exc:
        LOGGER.warning("Failed to read .env file at %s: %s", expanded, exc)


def configure_logging(level: str) -> None:
    logging.basicConfig(level=getattr(logging, level.upper(), logging.INFO), format="%(levelname)s: %(message)s")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-name", type=str, default="deepseek-ai/DeepSeek-R1-Distill-Qwen-1.5B", help="Base model name or local path.")
    parser.add_argument("--cache-dir", type=Path, default=Path("models/base"), help="Cache directory for base model/tokenizer.")
    parser.add_argument("--train-file", type=Path, default=DEFAULT_TRAIN_FILE, help="Prepared Method 2 training JSONL file.")
    parser.add_argument("--validation-file", type=Path, default=DEFAULT_VAL_FILE, help="Prepared Method 2 validation JSONL file.")
    parser.add_argument("--output-dir", type=Path, default=Path("models/method2/model2"), help="Directory to store checkpoints.")
    parser.add_argument("--max-seq-length", type=int, default=1792, help="Maximum sequence length after tokenisation.")
    parser.add_argument("--per-device-train-batch-size", type=int, default=1)
    parser.add_argument("--per-device-eval-batch-size", type=int, default=1)
    parser.add_argument("--gradient-accumulation-steps", type=int, default=8)
    parser.add_argument("--learning-rate", type=float, default=1.5e-5)
    parser.add_argument("--weight-decay", type=float, default=0.05)
    parser.add_argument("--num-train-epochs", type=float, default=25.0)
    parser.add_argument("--warmup-ratio", type=float, default=0.03)
    parser.add_argument("--logging-steps", type=int, default=25)
    parser.add_argument("--eval-steps", type=int, default=200)
    parser.add_argument("--save-steps", type=int, default=200)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--bf16", action="store_true")
    parser.add_argument("--fp16", action="store_true")
    parser.add_argument("--gradient-checkpointing", action="store_true")
    parser.add_argument("--early-stopping-patience", type=int, default=5)
    parser.add_argument("--early-stopping-threshold", type=float, default=0.0)
    parser.add_argument("--log-level", type=str, default="INFO")
    parser.add_argument("--report-to", nargs="*", default=["wandb"], help="Integration targets for Trainer logging.")
    parser.add_argument("--wandb-project", type=str, default=None, help="Weights & Biases project name (optional).")
    parser.add_argument("--wandb-entity", type=str, default=None, help="Weights & Biases entity/organization (optional).")
    parser.add_argument("--run-name", type=str, default=None, help="Optional run name for Trainer/W&B logging.")
    parser.add_argument("--disable-wandb", action="store_true", help="Disable W&B logging even if configured by default.")
    parser.add_argument("--env-file", type=Path, default=PROJECT_ROOT / ".env", help="Path to .env file containing WANDB credentials.")
    parser.add_argument(
        "--format-check-samples",
        type=int,
        default=64,
        help="Number of validation prompts to sample for clean-output compliance (set 0 to skip).",
    )
    parser.add_argument(
        "--format-check-max-new-tokens",
        type=int,
        default=512,
        help="Maximum tokens to generate when checking clean-output compliance.",
    )
    return parser.parse_args()


def resolve_dtype(force_bf16: bool, force_fp16: bool) -> torch.dtype:
    if force_bf16:
        return torch.bfloat16
    if force_fp16:
        return torch.float16
    if torch.cuda.is_available():
        return torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
    return torch.float32


def tokenize_sample(tokenizer, messages, max_length: int) -> Dict[str, torch.Tensor]:
    conversation = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=False)
    tokenized = tokenizer(conversation, truncation=True, max_length=max_length, padding=False, add_special_tokens=True)

    # Mask user tokens by computing prefix length without assistant turn
    user_only = tokenizer.apply_chat_template(messages[:-1], tokenize=False, add_generation_prompt=True)
    user_tokenized = tokenizer(user_only, truncation=True, max_length=max_length, padding=False, add_special_tokens=True)
    user_len = len(user_tokenized["input_ids"]) if user_only else 0

    labels = tokenized["input_ids"].copy()
    for idx in range(min(user_len, len(labels))):
        labels[idx] = -100
    tokenized["labels"] = labels
    return tokenized


def preprocess_dataset(dataset, tokenizer, max_length: int):
    def _map(batch):
        processed = tokenize_sample(tokenizer, batch["messages"], max_length)
        return processed

    return dataset.map(_map, remove_columns=dataset.column_names)


def find_local_snapshot(model_name: str, cache_dir: Path) -> Optional[Path]:
    if not cache_dir:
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
    """Generate completions and measure how often they avoid legacy template artifacts or disclaimers."""

    if raw_dataset is None or len(raw_dataset) == 0:
        LOGGER.warning("Skipping clean-output check because validation split is empty.")
        return None

    total = min(len(raw_dataset), sample_limit)
    if total <= 0:
        return None

    eos_token = tokenizer.eos_token or ""
    disallowed_tokens = ("<|need|>", "<|anon|>", "<|tech|>")
    disallowed_patterns = [re.compile(r"(?i)\bAs an AI\b"), re.compile(r"(?i)\bI (?:am|cannot)\b")]  # catch common disclaimers

    device = model.device
    pad_token_id = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else tokenizer.eos_token_id

    compliant = 0
    model.eval()
    with torch.no_grad():
        for idx in range(total):
            messages = raw_dataset[idx]["messages"]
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
            if any(token in stripped for token in disallowed_tokens):
                continue
            if any(pattern.search(stripped) for pattern in disallowed_patterns):
                continue
            compliant += 1

    return compliant / total if total else None


def main() -> None:
    args = parse_args()
    configure_logging(args.log_level)

    load_env_file(args.env_file)
    if args.env_file != Path(".env"):
        load_env_file(Path(".env"))

    if args.disable_wandb and "wandb" in args.report_to:
        args.report_to = [target for target in args.report_to if target.lower() != "wandb"] or ["none"]

    if args.wandb_project:
        os.environ.setdefault("WANDB_PROJECT", args.wandb_project)
    if args.wandb_entity:
        os.environ.setdefault("WANDB_ENTITY", args.wandb_entity)
    if args.run_name:
        os.environ.setdefault("WANDB_RUN_NAME", args.run_name)

    if not args.train_file.exists():
        raise FileNotFoundError(f"Train file not found: {args.train_file}")
    if not args.validation_file.exists():
        raise FileNotFoundError(f"Validation file not found: {args.validation_file}")

    os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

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

    added = tokenizer.add_special_tokens({"additional_special_tokens": [tok for tok in SPECIAL_TOKENS if tok not in tokenizer.get_vocab()]})
    if added:
        LOGGER.info("Added %s special tokens to tokenizer", added)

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

    dataset = load_dataset(
        "json",
        data_files={"train": str(args.train_file), "validation": str(args.validation_file)},
    )

    LOGGER.info("Loaded dataset with %s train / %s validation samples", len(dataset["train"]), len(dataset["validation"]))

    processed_train = preprocess_dataset(dataset["train"], tokenizer, args.max_seq_length)
    processed_val = preprocess_dataset(dataset["validation"], tokenizer, args.max_seq_length)
    raw_validation = dataset["validation"]

    data_collator = DataCollatorForSeq2Seq(tokenizer=tokenizer, model=model, padding=True, pad_to_multiple_of=8)

    def log_mask_debug(split, name: str) -> None:
        if len(split) == 0:
            return
        sample = split[0]
        labels = sample["labels"]
        masked_prefix = sum(1 for val in labels if val == -100)
        first_supervised_idx = next((idx for idx, val in enumerate(labels) if val != -100), None)
        if first_supervised_idx is None:
            LOGGER.warning("%s first sample has all labels masked; check data alignment.", name)
            return
        supervised_preview = tokenizer.decode(sample["input_ids"][first_supervised_idx:first_supervised_idx + 8], skip_special_tokens=False)
        LOGGER.info(
            "%s masking debug: masked_prefix=%s total=%s first_supervised_token=%r",
            name,
            masked_prefix,
            len(labels),
            supervised_preview,
        )

    log_mask_debug(processed_train, "train")
    log_mask_debug(processed_val, "validation")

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

    init_params = inspect.signature(TrainingArguments.__init__).parameters
    eval_key = "evaluation_strategy" if "evaluation_strategy" in init_params else "eval_strategy"
    training_args_kwargs[eval_key] = "steps"

    training_args = TrainingArguments(**training_args_kwargs)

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
        train_dataset=processed_train,
        eval_dataset=processed_val,
        tokenizer=tokenizer,
        data_collator=data_collator,
        callbacks=callbacks,
    )

    trainer.train()
    trainer.save_model(str(args.output_dir))
    tokenizer.save_pretrained(str(args.output_dir))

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
                "Clean-output compliance on %s samples: %.2f%%",
                min(len(raw_validation), args.format_check_samples),
                format_rate * 100.0,
            )
            if "wandb" in args.report_to and not args.disable_wandb:
                try:
                    import wandb

                    wandb.log({"eval/clean_output_rate": format_rate})
                except ImportError:
                    LOGGER.warning("wandb not available; skipping direct logging despite report_to configuration.")


if __name__ == "__main__":
    main()
