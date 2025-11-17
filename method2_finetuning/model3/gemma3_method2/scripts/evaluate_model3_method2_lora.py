#!/usr/bin/env python3
"""Evaluate the Gemma-3 Method 2 / Model 3 LoRA best checkpoint using the standard metrics."""
from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path
from typing import Any, Dict, List

import pandas as pd
import torch
from peft import PeftModel
from tqdm.auto import tqdm
from transformers import AutoModelForCausalLM, AutoTokenizer
import transformers

# Compatibility shim for transformers activations expected by AWQ / PEFT
if not hasattr(transformers.activations, "PytorchGELUTanh"):
    import torch.nn as nn

    class PytorchGELUTanh(nn.Module):
        def __init__(self):
            super().__init__()
            self.gelu = nn.GELU(approximate="tanh")

        def forward(self, x):
            return self.gelu(x)

    transformers.activations.PytorchGELUTanh = PytorchGELUTanh

from evaluate_model3_method2 import (
    PREDICTION_COLUMNS,
    append_record_to_workbook,
    evaluate,
    generate_prediction,
    initialize_prediction_workbook,
    load_testing_rows,
    parse_json_field,
    plot_confusion_matrix,
    plot_metrics,
    prepare_messages,
)

LOGGER = logging.getLogger("evaluate_model3_method2_lora")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--excel-path",
        type=Path,
        default=Path("dataset/testing/testing_dataset.xlsx"),
        help="Testing workbook containing evaluation rows.",
    )
    parser.add_argument(
        "--sheet",
        type=str,
        default="Sheet1",
        help="Worksheet name to evaluate.",
    )
    parser.add_argument(
        "--adapter-path",
        type=Path,
        default=Path("models/finetuned/gemma3_method2_model3_lora/best_model"),
        help="Path to the saved LoRA adapter (best model directory).",
    )
    parser.add_argument(
        "--base-model",
        type=str,
        default="google/gemma-3-1b-it",
        help="Base Gemma-3 model name or path to merge the LoRA adapter with.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("reports/model3_lora__main_evaluation"),
        help="Directory where predictions, metrics, and plots will be stored.",
    )
    parser.add_argument("--max-samples", type=int, default=0, help="Process only the first N rows (0 = all).")
    parser.add_argument("--max-new-tokens", type=int, default=512)
    parser.add_argument("--temperature", type=float, default=0.0)
    parser.add_argument("--top-p", type=float, default=0.9)
    parser.add_argument("--log-level", type=str, default="INFO", choices=["DEBUG", "INFO", "WARNING", "ERROR"])
    return parser.parse_args()


def load_lora_model(base_model: str, adapter_path: Path):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    tokenizer = AutoTokenizer.from_pretrained(adapter_path, trust_remote_code=True)
    tokenizer.padding_side = "left"
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    torch_dtype = torch.bfloat16 if torch.cuda.is_available() and torch.cuda.is_bf16_supported() else torch.float16
    model = AutoModelForCausalLM.from_pretrained(
        base_model,
        torch_dtype=torch_dtype,
        trust_remote_code=True,
        device_map="auto" if torch.cuda.is_available() else None,
    )
    model = PeftModel.from_pretrained(model, str(adapter_path))
    if not torch.cuda.is_available():
        model.to(device)
    model.eval()
    return model, tokenizer, device


def evaluate_lora(args: argparse.Namespace) -> None:
    logging.basicConfig(level=getattr(logging, args.log_level), format="%(levelname)s: %(message)s")

    df = load_testing_rows(args.excel_path, args.sheet, args.max_samples)
    if df.empty:
        raise SystemExit("No rows flagged as needing anonymization were found in the testing dataset.")

    output_dir = args.output_dir
    output_dir.mkdir(parents=True, exist_ok=True)
    excel_path = output_dir / "predictions.xlsx"
    if excel_path.exists():
        excel_path.unlink()
    initialize_prediction_workbook(excel_path, PREDICTION_COLUMNS)

    metrics_json_path = output_dir / "metrics.json"
    metrics_plot_path = output_dir / "metrics.png"
    confusion_json_path = output_dir / "technique_confusion.json"
    confusion_plot_path = output_dir / "technique_confusion.png"
    metrics_excel_path = output_dir / "metrics_summary.xlsx"

    LOGGER.info("Loading base model %s with adapter from %s", args.base_model, args.adapter_path)
    model, tokenizer, device = load_lora_model(args.base_model, args.adapter_path)

    results: List[Dict[str, Any]] = []
    for _, row in tqdm(df.iterrows(), total=len(df), desc="Evaluating LoRA model"):
        original = str(row.get("Original", "") or "").strip()
        anonymized = str(row.get("Improved Prompt", "") or "").strip()
        ground_truth = parse_json_field(row.get("Output", ""))
        technique = str(row.get("Anonymization Technique", "") or "").strip()

        messages = prepare_messages(original, anonymized)
        prediction_text = generate_prediction(
            model,
            tokenizer,
            messages,
            device,
            args.max_new_tokens,
            args.temperature,
            args.top_p,
        )
        try:
            prediction_json = json.loads(prediction_text)
        except json.JSONDecodeError:
            prediction_json = {}

        record = {
            "original": original,
            "anonymized": anonymized,
            "ground_truth_json": json.dumps(ground_truth, ensure_ascii=False),
            "predicted_json": prediction_text,
            "pred_pii": prediction_json.get("pii", {}) if isinstance(prediction_json, dict) else {},
            "pred_technique": prediction_json.get("anonymization_technique", "") if isinstance(prediction_json, dict) else "",
            "gt_pii": ground_truth,
            "gt_technique": technique,
        }
        results.append(record)
        append_record_to_workbook(record, excel_path)

    metrics, technique_confusion = evaluate(results)
    LOGGER.info("Evaluation metrics: %s", json.dumps(metrics, indent=2))

    with metrics_json_path.open("w", encoding="utf-8") as fp:
        json.dump({**metrics, "technique_confusion": technique_confusion}, fp, indent=2)

    plot_metrics(metrics, metrics_plot_path)
    plot_confusion_matrix(technique_confusion, confusion_plot_path)

    with confusion_json_path.open("w", encoding="utf-8") as fp:
        json.dump(technique_confusion, fp, indent=2)

    metrics_df = pd.DataFrame([
        {"metric": key, "value": value} for key, value in metrics.items()
    ])
    metrics_df.to_excel(metrics_excel_path, index=False)
    LOGGER.info("Saved prediction workbook, metrics JSON/Excel, and plots to %s", output_dir)


def main() -> None:
    args = parse_args()
    evaluate_lora(args)


if __name__ == "__main__":
    main()
