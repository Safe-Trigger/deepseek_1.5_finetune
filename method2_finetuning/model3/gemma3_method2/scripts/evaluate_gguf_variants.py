#!/usr/bin/env python3
"""Evaluate GGUF model variants on the testing dataset with parallel inference.

This script:
1. Loads all GGUF model variants from models/inference/gemma3_method2_model3/gguf/
2. Runs inference on all variants in parallel (concurrent execution)
3. Measures inference time per sample and per variant
4. Saves predictions to Excel (streaming, per-variant)
5. Computes same evaluation metrics as HF model evaluation
6. Generates comparison metrics and timing statistics

Output:
  - predictions_by_variant.xlsx: Per-variant predictions with inference times
  - metrics_comparison.json: Metrics for all variants
  - timing_comparison.json: Inference timing statistics per variant
  - metrics_comparison.png: Visual comparison of metrics across variants
  - timing_comparison.png: Inference time comparison
"""

from __future__ import annotations

import argparse
import json
import logging
import threading
import time
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Tuple

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from openpyxl import Workbook, load_workbook
from tqdm.auto import tqdm

try:
    from llama_cpp import Llama
except ImportError:
    raise RuntimeError(
        "llama-cpp-python is required. Install with: pip install llama-cpp-python"
    )

try:
    from transformers import AutoTokenizer
except ImportError:
    raise RuntimeError(
        "transformers is required. Install with: pip install transformers"
    )

PROJECT_ROOT = Path(__file__).resolve().parents[4]

SYSTEM_PROMPT = (
    "You are an anonymization auditor. Given the original text alongside its anonymized version, "
    "identify every piece of personally identifiable information (PII) that was removed or transformed. "
    "Respond strictly with JSON containing two keys: 'pii' (a mapping of PII type to list of strings) and "
    "'anonymization_technique' (one of the provided techniques). Do not include any prose, commentary, or extra keys."
)

USER_PROMPT = (
    "Analyze the ORIGINAL and ANONYMIZED texts to recover the PII list."
    "\n\nORIGINAL TEXT:\n{original}\n\nANONYMIZED TEXT:\n{anonymized}\n\n"
    "Return only JSON (no markdown) following this schema:\n"
    "{{\n  \"pii\": {{\"PII Type\": [\"value\"] }},\n  \"anonymization_technique\": \"technique\"\n}}"
)

LOGGER = logging.getLogger("evaluate_gguf_model3")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--excel-path",
        type=Path,
        default=Path("dataset/testing/testing_dataset.xlsx"),
        help="Testing workbook containing evaluation rows.",
    )
    parser.add_argument(
        "--gguf-dir",
        type=Path,
        default=Path("models/inference/gemma3_method2_model3/gguf"),
        help="Directory containing GGUF model variants.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("reports/method3_gguf_evaluation"),
        help="Directory where evaluation results will be stored.",
    )
    parser.add_argument(
        "--predictions-file",
        type=Path,
        default=None,
        help="Optional explicit path to predictions workbook (defaults to <output-dir>/predictions_by_variant.xlsx)",
    )
    parser.add_argument(
        "--metrics-only",
        action="store_true",
        help="Skip inference and compute metrics/timing from an existing predictions workbook.",
    )
    parser.add_argument("--sheet", type=str, default="Sheet1", help="Worksheet name to evaluate.")
    parser.add_argument("--max-samples", type=int, default=0, help="Process only the first N Need=Yes rows (0 = all).")
    parser.add_argument("--max-new-tokens", type=int, default=512)
    parser.add_argument("--temperature", type=float, default=0.2)
    parser.add_argument("--top-p", type=float, default=0.95)
    parser.add_argument("--n-threads", type=int, default=4, help="Number of parallel inference threads.")
    parser.add_argument(
        "--variant-workers",
        type=int,
        default=1,
        help="Number of variants to run concurrently (1 = sequential, higher values retry multiple GPUs).",
    )
    parser.add_argument("--n-gpu-layers", type=int, default=-1, help="Number of GPU layers to use (-1 = all/auto).")
    parser.add_argument("--n-ctx", type=int, default=2048, help="Context window size.")
    parser.add_argument("--log-level", type=str, default="INFO", choices=["DEBUG", "INFO", "WARNING", "ERROR"])
    parser.add_argument(
        "--skip-variants",
        type=str,
        default="Q2_K,Q3_K_M,Q3_K_S",
        help="Comma-separated variant names to exclude from evaluation (default skips known problematic quantizations).",
    )
    parser.add_argument(
        "--default-gpu-device",
        type=int,
        default=0,
        help="Default GPU device index to use for llama_cpp inference (overrides llama.cpp default).",
    )
    parser.add_argument(
        "--variant-gpu-map",
        type=str,
        default="",
        help="Comma-separated mappings of variant_name:gpu_index to pin variants to individual GPUs.",
    )
    return parser.parse_args()


def parse_variant_gpu_map(raw: str) -> Dict[str, int]:
    """Parse per-variant GPU mappings supplied as variant:device pairs."""

    mapping: Dict[str, int] = {}
    if not raw:
        return mapping

    for part in raw.split(","):
        part = part.strip()
        if not part:
            continue
        if ":" not in part:
            LOGGER.warning("Skipping invalid variant GPU mapping: %s", part)
            continue

        variant, device = part.split(":", 1)
        variant = variant.strip()
        device = device.strip()
        if not variant or not device:
            LOGGER.warning("Skipping malformed variant GPU mapping: %s", part)
            continue
        try:
            mapping[variant] = int(device)
        except ValueError:
            LOGGER.warning("Invalid GPU index for %s: %s", variant, device)
    return mapping


def normalize_text(value: str) -> str:
    if value is None:
        return ""
    return " ".join(value.strip().lower().split())


def repair_json_output(text: str) -> str:
    """Attempt to repair malformed JSON output from GGUF model.
    
    Handles common issues:
    - Trailing commas
    - Missing quotes around keys
    - Incomplete JSON (truncated output)
    - Extra curly braces/brackets
    - Escaped quotes inside strings
    """
    if not text or not isinstance(text, str):
        return "{}"
    
    text = text.strip()
    
    # Remove markdown code blocks if present
    if text.startswith("```"):
        text = text.split("```")[1] if len(text.split("```")) > 1 else text
    if text.startswith("json"):
        text = text[4:].strip()
    
    # Remove leading/trailing whitespace and braces that are clearly extra
    text = text.strip()
    
    # If it ends with incomplete array or object, try to close it
    open_braces = text.count("{") - text.count("}")
    open_brackets = text.count("[") - text.count("]")
    
    if open_braces > 0:
        text = text + "}" * open_braces
    if open_brackets > 0:
        text = text + "]" * open_brackets
    
    # Remove trailing commas before closing braces/brackets
    text = text.replace(",}", "}").replace(",]", "]")
    
    # Try to extract JSON object if it's embedded in text
    if "{" in text and "}" in text:
        start_idx = text.find("{")
        end_idx = text.rfind("}") + 1
        text = text[start_idx:end_idx]
    
    return text


def parse_json_field(value: Any) -> Dict[str, List[str]]:
    if isinstance(value, dict):
        return value
    if not isinstance(value, str):
        value = str(value)
    text = value.strip()
    if not text:
        return {}
    
    # Try direct parse first
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        pass
    
    # Try after removing newlines
    try:
        return json.loads(text.replace("\n", ""))
    except json.JSONDecodeError:
        pass
    
    # Try after repair
    try:
        repaired = repair_json_output(text)
        return json.loads(repaired)
    except json.JSONDecodeError:
        LOGGER.warning("Failed to parse JSON after repair: %s", text[:100])
        return {}


def apply_chat_template(
    tokenizer,
    messages: List[Dict[str, str]],
    model_path: Path,
) -> str:
    """Apply chat template to format messages for GGUF inference.
    
    Uses tokenizer.apply_chat_template like the HF model evaluation does.
    This ensures consistent prompt formatting between HF and GGUF models.
    """
    try:
        # Try using tokenizer's built-in chat template
        prompt = tokenizer.apply_chat_template(
            messages, 
            tokenize=False, 
            add_generation_prompt=True
        )
        return prompt
    except Exception as e:
        LOGGER.warning("Failed to apply tokenizer chat template: %s. Using fallback.", e)
        
        # Fallback: manual formatting for Gemma-3 style
        # This matches the chat_template.jinja format
        parts = []
        bos = tokenizer.bos_token or ""
        if bos:
            parts.append(bos)
        
        # Extract system message if present
        system_prefix = ""
        loop_start = 0
        if messages and messages[0].get("role") == "system":
            system_prefix = messages[0].get("content", "").strip() + "\n\n"
            loop_start = 1
        
        # Process messages
        for i, msg in enumerate(messages[loop_start:]):
            role = msg.get("role", "user")
            if role == "assistant":
                role = "model"
            
            content = msg.get("content", "").strip()
            
            # Add system prefix to first user message
            if i == 0 and system_prefix:
                content = system_prefix + content
            
            parts.append(f"<start_of_turn>{role}\n{content}<end_of_turn>\n")
        
        # Add generation prompt
        parts.append("<start_of_turn>model\n")
        
        return "".join(parts)


def load_testing_rows(path: Path, sheet: str, max_samples: int) -> pd.DataFrame:
    df = pd.read_excel(path, sheet_name=sheet)
    df = df[df.get("Need Anonymization", "").str.lower() == "yes"].copy()
    if max_samples > 0:
        df = df.head(max_samples)
    LOGGER.info("Loaded %d rows needing anonymization from %s", len(df), path)
    return df


def prepare_messages(original: str, anonymized: str) -> List[Dict[str, str]]:
    """Prepare messages for GGUF inference (matching HF model format)."""
    return [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": USER_PROMPT.format(original=original, anonymized=anonymized)},
    ]


def find_gguf_variants(gguf_dir: Path) -> Dict[str, Path]:
    """Find all GGUF model variants in directory."""
    variants = {}
    for variant_dir in sorted(gguf_dir.iterdir()):
        if not variant_dir.is_dir() or variant_dir.name.startswith("_"):
            continue
        gguf_files = list(variant_dir.glob("*.gguf"))
        if gguf_files:
            variants[variant_dir.name] = gguf_files[0]
    return variants


def generate_prediction_gguf(
    model: Llama,
    prompt: str,
    max_new_tokens: int,
    temperature: float,
    top_p: float,
    max_retries: int = 5,
) -> Tuple[str, float]:
    """Generate prediction with GGUF model and return text + inference time.
    
    Implements retry logic to handle truncation and malformed outputs.
    Increases max_new_tokens on retry to avoid truncation.
    Also adjusts temperature to encourage generation for lower-quality quantizations.
    """
    start = time.time()
    best_text = None
    current_max_tokens = max_new_tokens
    # Quantized variants often need a small amount of sampling noise to avoid
    # returning empty strings. Enforce a minimal temperature budget even when
    # the caller passes temperature=0.0 so we still get usable text.
    base_temp = max(temperature, 0.2)
    current_temp = base_temp
    base_top_p = max(min(top_p, 0.98), 0.8)
    current_top_p = base_top_p
    
    for attempt in range(max_retries):
        try:
            # For empty outputs, increase temperature to encourage generation
            if attempt > 0:
                current_temp = min(0.85, base_temp + (attempt * 0.1))
                current_top_p = min(0.995, base_top_p + (attempt * 0.01))
            
            response = model(
                prompt,
                max_tokens=current_max_tokens,
                temperature=current_temp,
                top_p=current_top_p,
                echo=False,
            )
            text = response["choices"][0]["text"].strip()
            LOGGER.debug(
                "GGUF attempt %d -> len=%d temp=%.2f top_p=%.3f",
                attempt + 1,
                len(text),
                current_temp,
                current_top_p,
            )
            
            # Check if output looks valid (has both pii and anonymization_technique)
            if text and _is_valid_json_response(text):
                best_text = text
                break
            
            # If text is empty or invalid, increase tokens and try again
            if not text:
                LOGGER.debug("Attempt %d: empty output, increasing tokens from %d to %d", 
                           attempt + 1, current_max_tokens, int(current_max_tokens * 2))
                current_max_tokens = int(current_max_tokens * 2)
            else:
                # Output exists but not valid JSON, try with more tokens
                LOGGER.debug("Attempt %d: invalid JSON, increasing tokens from %d to %d", 
                           attempt + 1, current_max_tokens, int(current_max_tokens * 1.5))
                current_max_tokens = int(current_max_tokens * 1.5)
            
        except Exception as e:
            LOGGER.debug("Generation attempt %d error: %s", attempt + 1, str(e)[:100])
            current_max_tokens = int(current_max_tokens * 1.5)
            continue
    
    inference_time = time.time() - start
    
    if best_text is None:
        best_text = ""
    
    # Try to repair if still not perfect
    if best_text and not _is_valid_json_response(best_text):
        best_text = repair_json_output(best_text)
    
    return best_text, inference_time


def _is_valid_json_response(text: str) -> bool:
    """Check if text contains valid JSON with required keys."""
    if not text or not text.strip():
        return False
    
    try:
        # Extract JSON from text
        if "{" not in text:
            return False
        
        start = text.find("{")
        end = text.rfind("}") + 1
        if start < 0 or end <= start:
            return False
        
        json_str = text[start:end]
        obj = json.loads(json_str)
        
        # Check if it has the required keys
        if not isinstance(obj, dict):
            return False
        
        has_pii = "pii" in obj and isinstance(obj["pii"], dict)
        has_technique = "anonymization_technique" in obj and isinstance(obj["anonymization_technique"], str)
        
        return has_pii and has_technique
        
    except (json.JSONDecodeError, ValueError, AttributeError):
        return False


def extract_values(pii_dict: Dict[str, Any]) -> List[Tuple[str, str]]:
    pairs: List[Tuple[str, str]] = []
    for pii_type, values in (pii_dict or {}).items():
        if not isinstance(values, Iterable):
            continue
        for value in values:
            if value is None:
                continue
            pairs.append((pii_type, value))
    return pairs


def score_detection(
    predicted: Dict[str, Any], ground_truth: Dict[str, Any]
) -> Tuple[float, float, float, float]:
    pred_pairs = extract_values(predicted)
    gt_pairs = extract_values(ground_truth)

    pred_values = Counter(normalize_text(value) for _, value in pred_pairs if value)
    gt_values = Counter(normalize_text(value) for _, value in gt_pairs if value)

    correct = 0
    for value, count in pred_values.items():
        available = gt_values.get(value, 0)
        matched = min(count, available)
        correct += matched
        gt_values[value] = max(0, available - matched)

    total_pred = sum(pred_values.values())
    total_gt = sum(count for count in Counter(normalize_text(v) for _, v in gt_pairs if v).values())

    precision = correct / total_pred if total_pred else 0.0
    recall = correct / total_gt if total_gt else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    exact_match = float(json.dumps(predicted, sort_keys=True) == json.dumps(ground_truth, sort_keys=True))

    return precision, recall, f1, exact_match


def score_type_accuracy(predicted: Dict[str, Any], ground_truth: Dict[str, Any]) -> Tuple[int, int]:
    gt_map = defaultdict(set)
    for pii_type, values in (ground_truth or {}).items():
        for value in values or []:
            gt_map[pii_type].add(normalize_text(value))

    correct = 0
    total = 0
    for pii_type, values in (predicted or {}).items():
        for value in values or []:
            total += 1
            if normalize_text(value) in gt_map.get(pii_type, set()):
                correct += 1
    return correct, total


def score_technique(predicted: str, ground_truth: str) -> Tuple[int, str, str]:
    pred_norm = normalize_text(predicted)
    gt_norm = normalize_text(ground_truth)
    return int(pred_norm == gt_norm and bool(gt_norm)), gt_norm, pred_norm


def compute_macro_f1(true_labels: List[str], pred_labels: List[str]) -> float:
    labels = sorted(set(true_labels))
    if not labels:
        return 0.0
    f1_scores = []
    for label in labels:
        tp = sum(1 for t, p in zip(true_labels, pred_labels) if t == label and p == label)
        fp = sum(1 for t, p in zip(true_labels, pred_labels) if t != label and p == label)
        fn = sum(1 for t, p in zip(true_labels, pred_labels) if t == label and p != label)
        precision = tp / (tp + fp) if (tp + fp) else 0.0
        recall = tp / (tp + fn) if (tp + fn) else 0.0
        f1 = 2 * precision * recall / (precision + recall) if (precision + recall) else 0.0
        f1_scores.append(f1)
    return float(np.mean(f1_scores))


def evaluate_predictions(predictions: List[Dict[str, Any]]) -> Dict[str, float]:
    """Compute evaluation metrics from predictions."""
    detection_precisions = []
    detection_recalls = []
    detection_f1s = []
    exact_matches = []
    correct_type = 0
    total_type = 0
    technique_hits = 0
    techniques_true: List[str] = []
    techniques_pred: List[str] = []

    for record in predictions:
        precision, recall, f1, exact = score_detection(record["pred_pii"], record["gt_pii"])
        detection_precisions.append(precision)
        detection_recalls.append(recall)
        detection_f1s.append(f1)
        exact_matches.append(exact)

        ct, tt = score_type_accuracy(record["pred_pii"], record["gt_pii"])
        correct_type += ct
        total_type += tt

        technique_match, gt_label, pred_label = score_technique(record["pred_technique"], record["gt_technique"])
        technique_hits += technique_match
        techniques_true.append(gt_label)
        techniques_pred.append(pred_label)

    metrics = {
        "precision": float(np.mean(detection_precisions)) if detection_precisions else 0.0,
        "recall": float(np.mean(detection_recalls)) if detection_recalls else 0.0,
        "f1": float(np.mean(detection_f1s)) if detection_f1s else 0.0,
        "exact_match": float(np.mean(exact_matches)) if exact_matches else 0.0,
        "type_accuracy": correct_type / total_type if total_type else 0.0,
        "technique_accuracy": technique_hits / len(predictions) if predictions else 0.0,
        "technique_macro_f1": compute_macro_f1(techniques_true, techniques_pred),
    }
    return metrics


def initialize_variant_workbook(path: Path, variant_name: str) -> None:
    """Initialize Excel workbook for a variant with header row."""
    columns = [
        "original",
        "anonymized",
        "ground_truth_json",
        "predicted_json",
        "pred_pii",
        "pred_technique",
        "gt_pii",
        "gt_technique",
        "inference_time_ms",
    ]
    if not path.exists():
        wb = Workbook()
        ws = wb.active
        ws.title = variant_name[:31]  # Sheet name limit
        ws.append(columns)
        wb.save(path)
    else:
        wb = load_workbook(path)
        if variant_name not in wb.sheetnames:
            ws = wb.create_sheet(variant_name[:31])
            ws.append(columns)
            wb.save(path)


def append_record_to_variant_sheet(
    record: Dict[str, Any], path: Path, variant_name: str, lock: Optional[threading.Lock] = None
) -> None:
    """Append prediction record to variant sheet in a thread-safe way."""

    def _write() -> None:
        wb = load_workbook(path)
        sheet_name = variant_name[:31]
        if sheet_name not in wb.sheetnames:
            ws = wb.create_sheet(sheet_name)
            columns = [
                "original",
                "anonymized",
                "ground_truth_json",
                "predicted_json",
                "pred_pii",
                "pred_technique",
                "gt_pii",
                "gt_technique",
                "inference_time_ms",
            ]
            ws.append(columns)
        else:
            ws = wb[sheet_name]

        row = [
            record.get("original", ""),
            record.get("anonymized", ""),
            record.get("ground_truth_json", ""),
            record.get("predicted_json", ""),
            json.dumps(record.get("pred_pii", {}), ensure_ascii=False),
            record.get("pred_technique", ""),
            json.dumps(record.get("gt_pii", {}), ensure_ascii=False),
            record.get("gt_technique", ""),
            record.get("inference_time_ms", 0),
        ]
        ws.append(row)
        wb.save(path)

    if lock:
        with lock:
            _write()
    else:
        _write()


def load_predictions_from_workbook(path: Path) -> Tuple[Dict[str, List[Dict[str, Any]]], Dict[str, Dict[str, float]]]:
    """Load predictions and timing stats from an existing Excel workbook."""
    if not path.exists():
        raise FileNotFoundError(f"Predictions workbook not found: {path}")

    wb = load_workbook(path, read_only=True)
    predictions: Dict[str, List[Dict[str, Any]]] = {}
    timings: Dict[str, Dict[str, float]] = {}

    for sheet_name in wb.sheetnames:
        ws = wb[sheet_name]
        sheet_predictions: List[Dict[str, Any]] = []
        inference_times: List[float] = []

        for row in ws.iter_rows(min_row=2, values_only=True):
            (
                original,
                anonymized,
                ground_truth_json,
                predicted_json,
                pred_pii_json,
                pred_technique,
                gt_pii_json,
                gt_technique,
                inf_ms,
            ) = row

            def parse_json_safe(payload: Any) -> Any:
                if payload in (None, ""):
                    return {}
                if isinstance(payload, (dict, list)):
                    return payload
                try:
                    return json.loads(payload)
                except Exception:
                    return {}

            record = {
                "original": original or "",
                "anonymized": anonymized or "",
                "ground_truth_json": ground_truth_json or "",
                "predicted_json": predicted_json or "",
                "pred_pii": parse_json_safe(pred_pii_json),
                "pred_technique": pred_technique or "",
                "gt_pii": parse_json_safe(gt_pii_json),
                "gt_technique": gt_technique or "",
                "inference_time_ms": float(inf_ms or 0.0),
            }
            sheet_predictions.append(record)
            inference_times.append(float(inf_ms or 0.0))

        predictions[sheet_name] = sheet_predictions
        timings[sheet_name] = {
            "avg_inference_time_ms": float(np.mean(inference_times)) if inference_times else 0.0,
            "min_inference_time_ms": float(np.min(inference_times)) if inference_times else 0.0,
            "max_inference_time_ms": float(np.max(inference_times)) if inference_times else 0.0,
            "median_inference_time_ms": float(np.median(inference_times)) if inference_times else 0.0,
            "total_samples": len(sheet_predictions),
        }

    return predictions, timings


def infer_with_variant(
    variant_name: str,
    model_path: Path,
    test_rows: pd.DataFrame,
    args: argparse.Namespace,
    tokenizer,
    model_dir: Path,
    excel_path: Path,
    excel_lock: threading.Lock,
    gpu_device: Optional[int],
) -> Tuple[str, List[Dict[str, Any]], List[float]]:
    """Run inference for a single model variant. Returns (variant_name, predictions, inference_times)."""
    predictions = []
    inference_times = []

    gpu_to_use = gpu_device if gpu_device is not None else args.default_gpu_device
    try:
        LOGGER.info("Loading model: %s on GPU device %s", variant_name, gpu_to_use)
        llm = Llama(
            model_path=str(model_path),
            n_gpu_layers=args.n_gpu_layers,
            main_gpu=gpu_to_use,
            n_threads=args.n_threads,
            n_ctx=args.n_ctx,
            verbose=False,
        )
    except Exception as e:
        LOGGER.error("Failed to load variant %s: %s", variant_name, e)
        return variant_name, [], []

    for _, row in tqdm(
        test_rows.iterrows(),
        total=len(test_rows),
        desc=f"Inferring {variant_name}",
        position=0,
        leave=True,
    ):
        original = str(row.get("Original", "") or "").strip()
        anonymized = str(row.get("Improved Prompt", "") or "").strip()
        ground_truth = parse_json_field(row.get("Output", ""))
        technique = str(row.get("Anonymization Technique", "") or "").strip()

        # Prepare messages and apply chat template (like HF model does)
        messages = prepare_messages(original, anonymized)
        prompt = apply_chat_template(tokenizer, messages, model_dir)

        try:
            prediction_text, inf_time = generate_prediction_gguf(
                llm,
                prompt,
                args.max_new_tokens,
                args.temperature,
                args.top_p,
                max_retries=3,
            )
            inference_times.append(inf_time)
        except Exception as e:
            LOGGER.warning("Inference failed for row: %s", e)
            prediction_text = ""
            inf_time = 0.0
            inference_times.append(inf_time)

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
            "inference_time_ms": round(inf_time * 1000, 2),
        }
        predictions.append(record)

        append_record_to_variant_sheet(record, excel_path, variant_name, lock=excel_lock)

    return variant_name, predictions, inference_times


def plot_metrics_comparison(
    all_metrics: Dict[str, Dict[str, float]],
    all_timings: Dict[str, Dict[str, float]],
    output_path: Path,
) -> None:
    """Create comparison plots for all variants."""
    variants = sorted(all_metrics.keys())
    metric_keys = ["precision", "recall", "f1", "exact_match", "type_accuracy", "technique_accuracy"]

    fig, axes = plt.subplots(2, 2, figsize=(14, 10))

    # Detection metrics
    det_data = {m: [all_metrics[v].get(m, 0) for v in variants] for m in metric_keys[:3]}
    axes[0, 0].bar(variants, det_data["precision"], label="Precision", alpha=0.7)
    axes[0, 0].bar(variants, det_data["recall"], label="Recall", alpha=0.7)
    axes[0, 0].bar(variants, det_data["f1"], label="F1", alpha=0.7)
    axes[0, 0].set_title("PII Detection Metrics")
    axes[0, 0].set_ylabel("Score")
    axes[0, 0].legend()
    axes[0, 0].tick_params(axis="x", rotation=45)
    axes[0, 0].set_ylim(0, 1)

    # Accuracy metrics
    acc_data = {m: [all_metrics[v].get(m, 0) for v in variants] for m in metric_keys[3:]}
    axes[0, 1].bar(variants, acc_data["exact_match"], label="Exact Match", alpha=0.7)
    axes[0, 1].bar(variants, acc_data["type_accuracy"], label="Type Accuracy", alpha=0.7)
    axes[0, 1].bar(variants, acc_data["technique_accuracy"], label="Technique Accuracy", alpha=0.7)
    axes[0, 1].set_title("Classification Accuracy")
    axes[0, 1].set_ylabel("Score")
    axes[0, 1].legend()
    axes[0, 1].tick_params(axis="x", rotation=45)
    axes[0, 1].set_ylim(0, 1)

    # Inference time
    avg_times = [all_timings[v]["avg_inference_time_ms"] for v in variants]
    axes[1, 0].bar(variants, avg_times, color="steelblue")
    axes[1, 0].set_title("Average Inference Time per Sample")
    axes[1, 0].set_ylabel("Time (ms)")
    axes[1, 0].tick_params(axis="x", rotation=45)

    # Throughput
    throughput = [1000 / t if t > 0 else 0 for t in avg_times]
    axes[1, 1].bar(variants, throughput, color="orange")
    axes[1, 1].set_title("Inference Throughput")
    axes[1, 1].set_ylabel("Samples per Second")
    axes[1, 1].tick_params(axis="x", rotation=45)

    fig.tight_layout()
    fig.savefig(output_path, dpi=200)
    plt.close(fig)
    LOGGER.info("Saved comparison plots to %s", output_path)


def main() -> None:
    args = parse_args()
    logging.basicConfig(
        level=getattr(logging, args.log_level.upper(), logging.INFO),
        format="[%(levelname)s] %(message)s",
    )

    # Setup
    output_dir = args.output_dir.resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    predictions_path = (args.predictions_file or (output_dir / "predictions_by_variant.xlsx")).resolve()

    all_predictions: Dict[str, List[Dict[str, Any]]] = {}
    all_timings: Dict[str, Dict[str, float]] = {}

    if args.metrics_only:
        LOGGER.info("Metrics-only mode: loading predictions from %s", predictions_path)
        loaded_predictions, loaded_timings = load_predictions_from_workbook(predictions_path)
        all_predictions.update(loaded_predictions)
        all_timings.update(loaded_timings)
    else:
        gguf_dir = args.gguf_dir.resolve()
        if not gguf_dir.exists():
            raise SystemExit(f"GGUF directory not found: {gguf_dir}")

        # Load test data
        test_rows = load_testing_rows(args.excel_path, args.sheet, args.max_samples)
        if test_rows.empty:
            raise SystemExit("No test rows found")

        # Find variants
        variants = find_gguf_variants(gguf_dir)
        if not variants:
            raise SystemExit(f"No GGUF variants found in {gguf_dir}")
        LOGGER.info("Found %d GGUF variants: %s", len(variants), ", ".join(variants.keys()))

        skip_variants = {
            name.strip()
            for name in (args.skip_variants or "").split(",")
            if name.strip()
        }
        if skip_variants:
            matched = sorted(name for name in variants if name in skip_variants)
            if matched:
                variants = {name: path for name, path in variants.items() if name not in matched}
                LOGGER.info("Excluding variants from evaluation: %s", ", ".join(matched))
            else:
                LOGGER.info("No matching variants found for skip list: %s", ", ".join(sorted(skip_variants)))

        if not variants:
            raise SystemExit("No GGUF variants remain after applying skip filters")

        variant_gpu_map = parse_variant_gpu_map(args.variant_gpu_map)
        if variant_gpu_map:
            missing = sorted(name for name in variant_gpu_map if name not in variants)
            if missing:
                LOGGER.warning(
                    "Variant GPU map contains names that were skipped or not found: %s",
                    ", ".join(missing),
                )
            LOGGER.info("Applying variant GPU map: %s", variant_gpu_map)

        # Prepare output files
        if predictions_path.exists():
            predictions_path.unlink()

        for variant_name in variants.keys():
            initialize_variant_workbook(predictions_path, variant_name)

        excel_lock = threading.Lock()

        # Load tokenizer for chat template formatting
        LOGGER.info("Loading tokenizer for chat template formatting")
        model_dir = Path("models/finetuned/gemma3_method2_model3")
        tokenizer = AutoTokenizer.from_pretrained(model_dir, trust_remote_code=True)

        # Run parallel inference
        max_variant_workers = max(1, min(len(variants), args.variant_workers))
        LOGGER.info(
            "Starting parallel inference on %d variants with up to %d concurrent workers",
            len(variants),
            max_variant_workers,
        )

        with ThreadPoolExecutor(max_workers=max_variant_workers) as executor:
            futures = {
                executor.submit(
                    infer_with_variant,
                    variant_name,
                    model_path,
                    test_rows,
                    args,
                    tokenizer,
                    model_dir,
                    predictions_path,
                    excel_lock,
                    variant_gpu_map.get(variant_name),
                ): variant_name
                for variant_name, model_path in variants.items()
            }

            for future in as_completed(futures):
                variant_name, predictions, inference_times = future.result()
                all_predictions[variant_name] = predictions
                all_timings[variant_name] = {
                    "avg_inference_time_ms": float(np.mean(inference_times)) if inference_times else 0.0,
                    "min_inference_time_ms": float(np.min(inference_times)) if inference_times else 0.0,
                    "max_inference_time_ms": float(np.max(inference_times)) if inference_times else 0.0,
                    "median_inference_time_ms": float(np.median(inference_times)) if inference_times else 0.0,
                    "total_samples": len(predictions),
                }

                LOGGER.info(
                    "Completed inference for %s: avg_time=%.2f ms, samples=%d",
                    variant_name,
                    all_timings[variant_name]["avg_inference_time_ms"],
                    len(predictions),
                )

        # Ensure we have data for every variant that wrote to disk even if inference future failed
        if not all_predictions:
            LOGGER.info(
                "Inference finished but in-memory predictions are empty; loading from %s before computing metrics",
                predictions_path,
            )
            loaded_predictions, loaded_timings = load_predictions_from_workbook(predictions_path)
            all_predictions.update(loaded_predictions)
            for name, stats in loaded_timings.items():
                all_timings.setdefault(name, stats)

    # Compute metrics
    LOGGER.info("Computing evaluation metrics for all variants")
    all_metrics: Dict[str, Dict[str, float]] = {}
    for variant_name, predictions in all_predictions.items():
        all_metrics[variant_name] = evaluate_predictions(predictions)
        LOGGER.info("Metrics for %s: %s", variant_name, json.dumps(all_metrics[variant_name], indent=2))

    # Save results
    metrics_path = output_dir / "metrics_comparison.json"
    with metrics_path.open("w", encoding="utf-8") as f:
        json.dump(all_metrics, f, indent=2)
    LOGGER.info("Saved metrics to %s", metrics_path)

    timing_path = output_dir / "timing_comparison.json"
    with timing_path.open("w", encoding="utf-8") as f:
        json.dump(all_timings, f, indent=2)
    LOGGER.info("Saved timing stats to %s", timing_path)

    # Create plots
    plot_path = output_dir / "metrics_comparison.png"
    plot_metrics_comparison(all_metrics, all_timings, plot_path)

    LOGGER.info("=" * 80)
    LOGGER.info("GGUF Evaluation Complete!")
    LOGGER.info("=" * 80)
    LOGGER.info("Results saved to: %s", output_dir)
    LOGGER.info("  - predictions_by_variant.xlsx: Per-variant predictions")
    LOGGER.info("  - metrics_comparison.json: Evaluation metrics")
    LOGGER.info("  - timing_comparison.json: Inference timing stats")
    LOGGER.info("  - metrics_comparison.png: Comparison plots")


if __name__ == "__main__":
    main()
