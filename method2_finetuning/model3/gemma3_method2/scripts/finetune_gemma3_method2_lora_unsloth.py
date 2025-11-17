#!/usr/bin/env python3
"""LoRA Fine-tune Gemma-3-1B for Method 2 / Model 3 anonymization using Unsloth."""
from __future__ import annotations

import argparse
import json
import logging
import os
import shutil
from pathlib import Path
from typing import Dict, List

import torch
from datasets import load_dataset
from unsloth import FastLanguageModel, is_bfloat16_supported
from trl import SFTTrainer
from transformers import TrainerCallback, TrainingArguments

# Compatibility shim for transformers activations
import transformers
if not hasattr(transformers.activations, 'PytorchGELUTanh'):
    import torch.nn as nn
    class PytorchGELUTanh(nn.Module):
        def __init__(self):
            super().__init__()
            self.gelu = nn.GELU(approximate="tanh")
    transformers.activations.PytorchGELUTanh = PytorchGELUTanh

LOGGER = logging.getLogger("finetune_gemma3_method2_lora")

DEFAULT_TRAIN_FILE = Path("../datasets/gemma3_method2_original_anon_train.jsonl")
DEFAULT_VAL_FILE = Path("../datasets/gemma3_method2_original_anon_val.jsonl")
DEFAULT_OUTPUT_DIR = Path("../../../models/finetuned/gemma3_method2_model3_lora")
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

    parser.add_argument("--max-seq-length", type=int, default=2048, help="Maximum sequence length")
    parser.add_argument("--per-device-train-batch-size", type=int, default=2, help="Batch size for training")
    parser.add_argument("--per-device-eval-batch-size", type=int, default=2, help="Batch size for evaluation")
    parser.add_argument("--gradient-accumulation-steps", type=int, default=4, help="Gradient accumulation steps")
    parser.add_argument("--learning-rate", type=float, default=2e-4, help="Learning rate")
    parser.add_argument("--weight-decay", type=float, default=0.01, help="Weight decay")
    parser.add_argument("--num-train-epochs", type=float, default=12, help="Number of training epochs")
    parser.add_argument("--warmup-ratio", type=float, default=0.03, help="Warmup ratio")
    parser.add_argument("--max-grad-norm", type=float, default=1.0, help="Max gradient norm")
    parser.add_argument("--lora-rank", type=int, default=16, help="LoRA rank")
    parser.add_argument("--lora-alpha", type=int, default=16, help="LoRA alpha")
    parser.add_argument("--lora-dropout", type=float, default=0.0, help="LoRA dropout")

    parser.add_argument("--save-steps", type=int, default=200, help="Save model every N steps")
    parser.add_argument("--eval-steps", type=int, default=200, help="Evaluate every N steps")
    parser.add_argument("--logging-steps", type=int, default=10, help="Log every N steps")
    return parser.parse_args()


def load_model_and_tokenizer(model_name: str, cache_dir: Path, max_seq_length: int, lora_rank: int, lora_alpha: int, lora_dropout: float):
    """Load model and tokenizer with LoRA configuration."""
    model, tokenizer = FastLanguageModel.from_pretrained(
        model_name=model_name,
        max_seq_length=max_seq_length,
        dtype=None,  # Auto-detect
        load_in_4bit=True,  # Use 4bit quantization
        cache_dir=str(cache_dir),
    )

    model = FastLanguageModel.get_peft_model(
        model,
        r=lora_rank,
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
        lora_alpha=lora_alpha,
        lora_dropout=lora_dropout,
        bias="none",
        use_gradient_checkpointing="unsloth",
        random_state=3407,
        use_rslora=False,
        loftq_config=None,
    )

    return model, tokenizer


def load_datasets(train_file: Path, eval_file: Path):
    """Load training and validation datasets."""
    train_dataset = load_dataset("json", data_files=str(train_file), split="train")
    eval_dataset = load_dataset("json", data_files=str(eval_file), split="train")
    return train_dataset, eval_dataset


def format_chat_template(example, tokenizer):
    """Format the messages into chat template."""
    messages = example["messages"]
    return {"text": tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=False)}


class TopKCheckpointCallback(TrainerCallback):
    """Keep only the top-k checkpoints according to the evaluation metric."""

    def __init__(self, top_k: int, metric_name: str, greater_is_better: bool):
        self.top_k = top_k
        self.metric_name = metric_name
        self.greater_is_better = greater_is_better
        self.top_checkpoints: List[Dict[str, float]] = []
        self._pending_metric: float | None = None
        self._pending_step: int | None = None

    def on_evaluate(self, args, state, control, metrics=None, **kwargs):
        if metrics is None or self.metric_name not in metrics:
            return
        self._pending_metric = metrics[self.metric_name]
        self._pending_step = state.global_step

    def on_save(self, args, state, control, **kwargs):
        if self._pending_metric is None or self._pending_step != state.global_step:
            return

        checkpoint_dir = os.path.join(args.output_dir, f"checkpoint-{state.global_step}")
        if not os.path.isdir(checkpoint_dir):
            LOGGER.warning("Checkpoint path %s not found when tracking top-%s checkpoints.", checkpoint_dir, self.top_k)
            self._pending_metric = None
            self._pending_step = None
            return

        LOGGER.info("Tracking checkpoint %s with %s=%.6f", checkpoint_dir, self.metric_name, self._pending_metric)
        self._add_checkpoint(checkpoint_dir, float(self._pending_metric))
        self._pending_metric = None
        self._pending_step = None

    def on_train_end(self, args, state, control, **kwargs):
        if not self.top_checkpoints:
            return
        manifest_path = Path(args.output_dir) / f"top_{self.top_k}_checkpoints.json"
        with open(manifest_path, "w", encoding="utf-8") as fp:
            json.dump(self.top_checkpoints, fp, indent=2)
        LOGGER.info("Wrote top-%s checkpoint manifest to %s", self.top_k, manifest_path)

    def _add_checkpoint(self, checkpoint_dir: str, metric_value: float) -> None:
        existing_idx = next((idx for idx, item in enumerate(self.top_checkpoints) if item["path"] == checkpoint_dir), None)
        record = {"path": checkpoint_dir, "metric": metric_value}
        if existing_idx is not None:
            self.top_checkpoints[existing_idx] = record
        else:
            self.top_checkpoints.append(record)

        self.top_checkpoints.sort(key=lambda item: item["metric"], reverse=self.greater_is_better)

        while len(self.top_checkpoints) > self.top_k:
            removed = self.top_checkpoints.pop(-1)
            removed_path = removed["path"]
            if os.path.isdir(removed_path):
                LOGGER.info("Removing checkpoint %s (metric=%.6f) to keep top-%s only.", removed_path, removed["metric"], self.top_k)
                shutil.rmtree(removed_path, ignore_errors=True)



def main():
    args = parse_args()
    configure_logging("INFO")

    # Ensure output directory exists
    args.output_dir.mkdir(parents=True, exist_ok=True)

    LOGGER.info("Loading model and tokenizer...")
    model, tokenizer = load_model_and_tokenizer(
        args.model_name, args.cache_dir, args.max_seq_length,
        args.lora_rank, args.lora_alpha, args.lora_dropout
    )

    LOGGER.info("Loading datasets...")
    train_dataset, eval_dataset = load_datasets(args.train_file, args.eval_file)

    # Format datasets
    train_dataset = train_dataset.map(lambda x: format_chat_template(x, tokenizer))
    eval_dataset = eval_dataset.map(lambda x: format_chat_template(x, tokenizer))

    LOGGER.info(f"Training samples: {len(train_dataset)}")
    LOGGER.info(f"Validation samples: {len(eval_dataset)}")

    # Training arguments
    training_args = TrainingArguments(
        output_dir=str(args.output_dir),
        per_device_train_batch_size=args.per_device_train_batch_size,
        per_device_eval_batch_size=args.per_device_eval_batch_size,
        gradient_accumulation_steps=args.gradient_accumulation_steps,
        learning_rate=args.learning_rate,
        weight_decay=args.weight_decay,
        num_train_epochs=args.num_train_epochs,
        warmup_ratio=args.warmup_ratio,
        max_grad_norm=args.max_grad_norm,
        logging_steps=args.logging_steps,
        save_steps=args.save_steps,
        eval_steps=args.eval_steps,
        eval_strategy="steps",
        save_strategy="steps",
        load_best_model_at_end=True,
        metric_for_best_model="eval_loss",
        greater_is_better=False,
        bf16=is_bfloat16_supported(),
        fp16=not is_bfloat16_supported(),
        report_to="none",  # Disable wandb/tensorboard
    )

    # Trainer
    trainer = SFTTrainer(
        model=model,
        tokenizer=tokenizer,
        train_dataset=train_dataset,
        eval_dataset=eval_dataset,
        dataset_text_field="text",
        max_seq_length=args.max_seq_length,
        dataset_num_proc=2,
        packing=False,  # Can make training 5x faster for short sequences
        args=training_args,
        callbacks=[
            TopKCheckpointCallback(
                top_k=3,
                metric_name=training_args.metric_for_best_model,
                greater_is_better=training_args.greater_is_better,
            )
        ],
    )

    LOGGER.info("Starting training...")
    trainer.train()

    LOGGER.info("Saving best model...")
    # Since load_best_model_at_end=True, trainer.model is the best model
    best_model_path = args.output_dir / "best_model"
    trainer.save_model(str(best_model_path))

    # Save LoRA adapters for the best model
    model.save_pretrained(str(best_model_path / "lora"))
    tokenizer.save_pretrained(str(best_model_path / "lora"))

    LOGGER.info(f"Best model saved to {best_model_path}")


if __name__ == "__main__":
    main()