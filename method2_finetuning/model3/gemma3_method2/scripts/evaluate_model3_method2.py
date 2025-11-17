#!/usr/bin/env python3
"""Evaluate the Gemma-3 Method 2 / Model 3 fine-tuned model on the testing dataset."""
from __future__ import annotations

import argparse
import json
import logging
import math
from collections import Counter, defaultdict
from collections.abc import Iterable
from pathlib import Path
from typing import Any, Dict, List, Tuple

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from openpyxl import Workbook, load_workbook
from tqdm.auto import tqdm
from transformers import AutoModelForCausalLM, AutoTokenizer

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

LOGGER = logging.getLogger("evaluate_model3_method2")

PREDICTION_SHEET_NAME = "predictions"
PREDICTION_COLUMNS = [
    "original",
    "anonymized",
    "ground_truth_json",
    "predicted_json",
    "pred_pii",
    "pred_technique",
    "gt_pii",
    "gt_technique",
]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--excel-path",
        type=Path,
        default=Path("dataset/testing/testing_dataset.xlsx"),
        help="Testing workbook containing evaluation rows.",
    )
    parser.add_argument(
        "--model-path",
        type=Path,
        default=Path("models/finetuned/gemma3_method2_model3"),
        help="Path to the fine-tuned Gemma-3 model directory.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("reports/method3_evaluation"),
        help="Directory where predictions, metrics, and plots will be stored.",
    )
    parser.add_argument("--sheet", type=str, default="Sheet1", help="Worksheet name to evaluate.")
    parser.add_argument("--max-samples", type=int, default=0, help="Process only the first N Need=Yes rows (0 = all).")
    parser.add_argument("--batch-size", type=int, default=1, help="Future use; currently inference runs sequentially.")
    parser.add_argument("--max-new-tokens", type=int, default=512)
    parser.add_argument("--temperature", type=float, default=0.0)
    parser.add_argument("--top-p", type=float, default=0.9)
    parser.add_argument(
        "--log-interval",
        type=int,
        default=50,
        help="How often (in rows) to emit an INFO log about inference progress.",
    )
    parser.add_argument("--log-level", type=str, default="INFO", choices=["DEBUG", "INFO", "WARNING", "ERROR"])
    return parser.parse_args()


def normalize_text(value: str) -> str:
    if value is None:
        return ""
    if not isinstance(value, str):
        value = str(value)
    return " ".join(value.strip().lower().split())


def parse_json_field(value: Any) -> Dict[str, List[str]]:
    if isinstance(value, dict):
        return value
    if not isinstance(value, str):
        value = str(value)
    text = value.strip()
    if not text:
        return {}
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        text = text.replace("\n", "")
        try:
            return json.loads(text)
        except json.JSONDecodeError:
            return {}


def _ensure_iterable_values(values: Any) -> List[Any]:
    """Return a list of values regardless of the container type."""
    if values is None:
        return []
    if isinstance(values, dict):
        values = list(values.values())
    if isinstance(values, str):
        return [values]
    if isinstance(values, Iterable):
        return [item for item in values if item is not None]
    return [values]


def load_testing_rows(path: Path, sheet: str, max_samples: int) -> pd.DataFrame:
    df = pd.read_excel(path, sheet_name=sheet)
    df = df[df.get("Need Anonymization", "").str.lower() == "yes"].copy()
    if max_samples > 0:
        df = df.head(max_samples)
    LOGGER.info("Loaded %d rows needing anonymization from %s", len(df), path)
    return df


def prepare_messages(original: str, anonymized: str) -> List[Dict[str, str]]:
    return [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": USER_PROMPT.format(original=original, anonymized=anonymized)},
    ]


def generate_prediction(
    model,
    tokenizer,
    messages: List[Dict[str, str]],
    device: torch.device,
    max_new_tokens: int,
    temperature: float,
    top_p: float,
) -> str:
    prompt = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    inputs = tokenizer(prompt, return_tensors="pt").to(device)
    input_length = inputs.input_ids.shape[-1]
    generation_kwargs = {
        "max_new_tokens": max_new_tokens,
        "temperature": temperature,
        "top_p": top_p,
        "do_sample": temperature > 0,
        "eos_token_id": tokenizer.eos_token_id,
        "pad_token_id": tokenizer.pad_token_id,
    }
    with torch.no_grad():
        outputs = model.generate(**inputs, **generation_kwargs)
    generated_ids = outputs[0][input_length:]
    text = tokenizer.decode(generated_ids, skip_special_tokens=True)
    return text.strip()


def extract_values(pii_dict: Dict[str, Any]) -> List[Tuple[str, str]]:
    pairs: List[Tuple[str, str]] = []
    for pii_type, values in (pii_dict or {}).items():
        for value in _ensure_iterable_values(values):
            if value is None:
                continue
            pairs.append((pii_type, value))
    return pairs


def score_detection(predicted: Dict[str, Any], ground_truth: Dict[str, Any]) -> Tuple[float, float, float, float, int, int, int]:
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

    return precision, recall, f1, exact_match, correct, total_pred, total_gt


def score_type_accuracy(predicted: Dict[str, Any], ground_truth: Dict[str, Any]) -> Tuple[int, int]:
    gt_map = defaultdict(set)
    for pii_type, values in (ground_truth or {}).items():
        for value in _ensure_iterable_values(values):
            gt_map[pii_type].add(normalize_text(value))

    correct = 0
    total = 0
    for pii_type, values in (predicted or {}).items():
        for value in _ensure_iterable_values(values):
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


def compute_jaccard_index(predicted: Dict[str, Any], ground_truth: Dict[str, Any]) -> float:
    pred_set = {normalize_text(value) for _, value in extract_values(predicted) if value}
    gt_set = {normalize_text(value) for _, value in extract_values(ground_truth) if value}
    if not pred_set and not gt_set:
        return 1.0
    union = pred_set | gt_set
    if not union:
        return 0.0
    intersection = pred_set & gt_set
    return len(intersection) / len(union)


def serialize_confusion(confusion: defaultdict[str, defaultdict[str, int]]) -> Dict[str, Dict[str, int]]:
    return {gt: dict(pred_map) for gt, pred_map in confusion.items()}


def evaluate(predictions: List[Dict[str, Any]]) -> Tuple[Dict[str, float], Dict[str, Dict[str, int]]]:
    detection_precisions = []
    detection_recalls = []
    detection_f1s = []
    exact_matches = []
    jaccards = []
    correct_type = 0
    total_type = 0
    technique_hits = 0
    techniques_true: List[str] = []
    techniques_pred: List[str] = []
    technique_confusion = defaultdict(lambda: defaultdict(int))

    micro_correct = 0
    micro_total_pred = 0
    micro_total_gt = 0
    gt_rows_with_pii = 0
    rows_with_hit = 0
    empty_gt_rows = 0
    empty_gt_correct = 0

    for record in predictions:
        precision, recall, f1, exact, correct, total_pred, total_gt = score_detection(record["pred_pii"], record["gt_pii"])
        detection_precisions.append(precision)
        detection_recalls.append(recall)
        detection_f1s.append(f1)
        exact_matches.append(exact)
        jaccards.append(compute_jaccard_index(record["pred_pii"], record["gt_pii"]))

        micro_correct += correct
        micro_total_pred += total_pred
        micro_total_gt += total_gt

        if total_gt > 0:
            gt_rows_with_pii += 1
            if correct > 0:
                rows_with_hit += 1
        else:
            empty_gt_rows += 1
            if total_pred == 0:
                empty_gt_correct += 1

        ct, tt = score_type_accuracy(record["pred_pii"], record["gt_pii"])
        correct_type += ct
        total_type += tt

        technique_match, gt_label, pred_label = score_technique(record["pred_technique"], record["gt_technique"])
        technique_hits += technique_match
        gt_label = gt_label or "<none>"
        pred_label = pred_label or "<none>"
        techniques_true.append(gt_label)
        techniques_pred.append(pred_label)
        technique_confusion[gt_label][pred_label] += 1

    precision_macro = float(np.mean(detection_precisions)) if detection_precisions else 0.0
    recall_macro = float(np.mean(detection_recalls)) if detection_recalls else 0.0
    f1_macro = float(np.mean(detection_f1s)) if detection_f1s else 0.0

    micro_precision = micro_correct / micro_total_pred if micro_total_pred else 0.0
    micro_recall = micro_correct / micro_total_gt if micro_total_gt else 0.0
    micro_f1 = 2 * micro_precision * micro_recall / (micro_precision + micro_recall) if (micro_precision + micro_recall) else 0.0

    hit_rate = rows_with_hit / gt_rows_with_pii if gt_rows_with_pii else 0.0
    empty_accuracy = empty_gt_correct / empty_gt_rows if empty_gt_rows else 0.0

    metrics = {
        "precision": precision_macro,
        "recall": recall_macro,
        "f1": f1_macro,
        "precision_micro": micro_precision,
        "recall_micro": micro_recall,
        "f1_micro": micro_f1,
        "exact_match": float(np.mean(exact_matches)) if exact_matches else 0.0,
        "pii_jaccard": float(np.mean(jaccards)) if jaccards else 0.0,
        "pii_hit_rate": hit_rate,
        "pii_empty_accuracy": empty_accuracy,
        "type_accuracy": correct_type / total_type if total_type else 0.0,
        "technique_accuracy": technique_hits / len(predictions) if predictions else 0.0,
        "technique_macro_f1": compute_macro_f1(techniques_true, techniques_pred),
    }
    return metrics, serialize_confusion(technique_confusion)


def plot_metrics(metrics: Dict[str, float], output_path: Path) -> None:
    fig, axes = plt.subplots(1, 3, figsize=(18, 4))

    det_keys = ["precision", "recall", "f1", "precision_micro", "recall_micro", "f1_micro", "type_accuracy"]
    det_values = [metrics.get(k, 0.0) for k in det_keys]
    axes[0].bar(det_keys, det_values, color="#4682b4")
    axes[0].set_ylim(0, 1)
    axes[0].set_title("PII Detection Metrics")
    axes[0].set_ylabel("Score")
    axes[0].tick_params(axis="x", rotation=35)

    coverage_keys = ["pii_hit_rate", "pii_empty_accuracy", "pii_jaccard", "exact_match"]
    coverage_values = [metrics.get(k, 0.0) for k in coverage_keys]
    axes[1].bar(coverage_keys, coverage_values, color="#6a5acd")
    axes[1].set_ylim(0, 1)
    axes[1].set_title("Coverage & Similarity Metrics")
    axes[1].tick_params(axis="x", rotation=25)

    tech_keys = ["technique_accuracy", "technique_macro_f1"]
    tech_values = [metrics.get(k, 0.0) for k in tech_keys]
    axes[2].bar(tech_keys, tech_values, color="#ffa500")
    axes[2].set_ylim(0, 1)
    axes[2].set_title("Technique Metrics")
    axes[2].tick_params(axis="x", rotation=15)

    fig.tight_layout()
    fig.savefig(output_path, dpi=200)
    plt.close(fig)


def plot_confusion_matrix(confusion: Dict[str, Dict[str, int]], output_path: Path) -> None:
    if not confusion:
        LOGGER.warning("Skipping confusion matrix plot because no technique labels were found.")
        return

    labels = sorted({label for label in confusion.keys()} | {pred for preds in confusion.values() for pred in preds.keys()})
    if not labels:
        LOGGER.warning("Skipping confusion matrix plot because label list is empty.")
        return

    matrix = np.zeros((len(labels), len(labels)), dtype=int)
    for i, gt_label in enumerate(labels):
        for j, pred_label in enumerate(labels):
            matrix[i, j] = confusion.get(gt_label, {}).get(pred_label, 0)

    fig, ax = plt.subplots(figsize=(6, 5))
    im = ax.imshow(matrix, cmap="Blues")
    ax.set_xticks(range(len(labels)))
    ax.set_yticks(range(len(labels)))
    ax.set_xticklabels(labels, rotation=45, ha="right")
    ax.set_yticklabels(labels)
    ax.set_xlabel("Predicted")
    ax.set_ylabel("Ground Truth")
    ax.set_title("Anonymization Technique Confusion")

    for i in range(len(labels)):
        for j in range(len(labels)):
            ax.text(j, i, matrix[i, j], ha="center", va="center", color="black")

    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    fig.tight_layout()
    fig.savefig(output_path, dpi=200)
    plt.close(fig)


def initialize_prediction_workbook(path: Path, columns: List[str], sheet_name: str = PREDICTION_SHEET_NAME) -> None:
    if not path.exists():
        wb = Workbook()
        ws = wb.active
        ws.title = sheet_name
        ws.append(columns)
        wb.save(path)
        return

    wb = load_workbook(path)
    if sheet_name not in wb.sheetnames:
        ws = wb.create_sheet(sheet_name)
        ws.append(columns)
    else:
        ws = wb[sheet_name]
        if ws.max_row == 0:
            ws.append(columns)
    wb.save(path)


def record_to_excel_row(record: Dict[str, Any]) -> List[Any]:
    return [
        record.get("original", ""),
        record.get("anonymized", ""),
        record.get("ground_truth_json", ""),
        record.get("predicted_json", ""),
        json.dumps(record.get("pred_pii", {}), ensure_ascii=False),
        record.get("pred_technique", ""),
        json.dumps(record.get("gt_pii", {}), ensure_ascii=False),
        record.get("gt_technique", ""),
    ]


def append_record_to_workbook(record: Dict[str, Any], path: Path, sheet_name: str = PREDICTION_SHEET_NAME) -> None:
    wb = load_workbook(path)
    if sheet_name not in wb.sheetnames:
        ws = wb.create_sheet(sheet_name)
        ws.append(PREDICTION_COLUMNS)
    else:
        ws = wb[sheet_name]
        if ws.max_row == 0:
            ws.append(PREDICTION_COLUMNS)
    ws.append(record_to_excel_row(record))
    wb.save(path)


def main() -> None:
    args = parse_args()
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
    metrics_path = output_dir / "metrics.json"
    plot_path = output_dir / "metrics.png"
    confusion_json_path = output_dir / "technique_confusion.json"
    confusion_plot_path = output_dir / "technique_confusion.png"

    LOGGER.info("Loading model from %s", args.model_path)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    tokenizer = AutoTokenizer.from_pretrained(args.model_path, trust_remote_code=True)
    tokenizer.padding_side = "left"
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    model = AutoModelForCausalLM.from_pretrained(
        args.model_path,
        torch_dtype=torch.bfloat16 if torch.cuda.is_available() and torch.cuda.is_bf16_supported() else torch.float16,
        trust_remote_code=True,
        device_map="auto" if torch.cuda.is_available() else None,
    )
    if not torch.cuda.is_available():
        model.to(device)

    total_rows = len(df)
    LOGGER.info(
        "Beginning inference with model %s over %d rows (log interval=%d)",
        args.model_path,
        total_rows,
        max(1, args.log_interval),
    )

    results: List[Dict[str, Any]] = []
    for idx, (_, row) in enumerate(tqdm(df.iterrows(), total=total_rows, desc="Evaluating"), start=1):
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

        log_interval = max(1, args.log_interval)
        if idx % log_interval == 0 or idx == total_rows:
            LOGGER.info("Model %s processed %d/%d rows", args.model_path, idx, total_rows)

    metrics, technique_confusion = evaluate(results)
    LOGGER.info("Evaluation metrics: %s", json.dumps(metrics, indent=2))

    LOGGER.info("Incrementally wrote detailed predictions to %s", excel_path)

    metrics_payload = dict(metrics)
    metrics_payload["technique_confusion"] = technique_confusion
    with metrics_path.open("w", encoding="utf-8") as f:
        json.dump(metrics_payload, f, indent=2)
    LOGGER.info("Saved metric summary to %s", metrics_path)

    plot_metrics(metrics, plot_path)
    LOGGER.info("Saved metric visualization to %s", plot_path)

    with confusion_json_path.open("w", encoding="utf-8") as f:
        json.dump(technique_confusion, f, indent=2)
    LOGGER.info("Saved technique confusion matrix to %s", confusion_json_path)

    plot_confusion_matrix(technique_confusion, confusion_plot_path)
    LOGGER.info("Saved technique confusion heatmap to %s", confusion_plot_path)


if __name__ == "__main__":
    main()
