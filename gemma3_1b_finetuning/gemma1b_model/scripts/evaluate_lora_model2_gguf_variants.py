#!/usr/bin/env python3
"""Evaluate Gemma3 Method2 Model2 LoRA GGUF variants on the testing dataset.

This script mirrors the metrics collected by ``evaluate_lora_model2_testing.py`` but
runs inference via llama.cpp GGUF checkpoints instead of the HF/PEFT model. It can
process every variant found under ``models/inference/gemma3_method2_model3/gguf``
and stores per-variant predictions, metrics, and timing information.
"""
from __future__ import annotations

import argparse
import json
import logging
import re
import time
import zipfile
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Tuple

import numpy as np
import pandas as pd
from llama_cpp import Llama
from openpyxl import Workbook, load_workbook
from openpyxl.utils.exceptions import InvalidFileException
from rouge_score import rouge_scorer
from sklearn.metrics import accuracy_score, confusion_matrix, precision_recall_fscore_support
from tqdm import tqdm
from nltk.translate.bleu_score import SmoothingFunction, corpus_bleu

LOGGER = logging.getLogger("lora_model2_gguf_eval")

SYSTEM_PROMPT = (
    "You are an anonymization assistant. First detect whether the text contains personally "
    "identifiable or sensitive information. If none is present, return the original text unchanged. "
    "If PII is present, anonymize using only one or more of these techniques: Generalization, Masking, "
    "Pseudonymization. Choose technique(s) based on context and privacy/utility tradeoff; do not invent facts. "
    "Output ONLY the anonymized text, without any explanations or labels."
)


def configure_logging(level: str) -> None:
    logging.basicConfig(
        level=getattr(logging, level.upper(), logging.INFO),
        format="%(asctime)s - %(name)s - %(levelname)s - %(message)s",
    )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--test-file",
        type=Path,
        default=Path("dataset/testing/testing_dataset.xlsx"),
        help="Path to the testing dataset workbook",
    )
    parser.add_argument(
        "--gguf-dir",
        type=Path,
        default=Path("models/inference/gemma3_method2_model2_lora/gguf"),
        help="Directory containing GGUF variants of the LoRA model",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("reports/model2_lora_gguf_evaluation"),
        help="Directory where reports/results will be stored",
    )
    parser.add_argument(
        "--max-samples",
        type=str,
        default=None,
        help="Limit number of samples (int), 'None', or 'all'",
    )
    parser.add_argument(
        "--include-variants",
        type=str,
        default="",
        help="Comma-separated list of variant names to include (default: all discovered)",
    )
    parser.add_argument(
        "--skip-variants",
        type=str,
        default="",
        help="Comma-separated list of variant names to skip",
    )
    parser.add_argument("--max-new-tokens", type=int, default=256)
    parser.add_argument("--temperature", type=float, default=0.1)
    parser.add_argument("--top-p", type=float, default=0.95)
    parser.add_argument("--n-threads", type=int, default=8)
    parser.add_argument(
        "--n-gpu-layers",
        type=int,
        default=-1,
        help="Number of layers to offload to GPU (-1 lets llama.cpp decide)",
    )
    parser.add_argument("--main-gpu", type=int, default=0)
    parser.add_argument("--n-ctx", type=int, default=2048)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--log-level", type=str, default="INFO", choices=["DEBUG", "INFO", "WARNING", "ERROR"])
    parser.add_argument(
        "--save-frequency",
        type=int,
        default=10,
        help="Progress log frequency (Excel still updates after every sample)",
    )
    parser.add_argument(
        "--max-retries",
        type=int,
        default=3,
        help="Number of generation retries per sample",
    )
    return parser.parse_args()


def format_chat_messages(messages: List[Dict[str, str]]) -> str:
    formatted = ""
    if messages and messages[0]["role"] == "system":
        system_content = messages[0]["content"].strip()
        if len(messages) > 1 and messages[1]["role"] == "user":
            user_content = messages[1]["content"].strip()
            formatted += f"<start_of_turn>user\n{system_content} {user_content}<end_of_turn>\n"
            messages = messages[2:]
        else:
            messages = messages[1:]
    for message in messages:
        role = message["role"]
        content = message["content"].strip()
        if role == "user":
            formatted += f"<start_of_turn>user\n{content}<end_of_turn>\n"
        elif role == "assistant":
            formatted += f"<start_of_turn>model\n{content}<end_of_turn>\n"
    formatted += "<start_of_turn>model\n"
    return formatted


def normalize_text(text: str) -> str:
    return re.sub(r"\s+", " ", str(text).strip().lower())


def extract_need_prediction(original_text: str, response: str) -> str:
    if not response or response.startswith("[ERROR"):
        return "Error"
    original_norm = normalize_text(original_text)
    response_norm = normalize_text(response)
    if original_norm == response_norm:
        return "No"
    if not response_norm:
        return "Unknown"
    original_words = set(original_norm.split())
    response_words = set(response_norm.split())
    if original_words and response_words:
        similarity = len(original_words & response_words) / max(len(original_words), len(response_words))
        if similarity > 0.90:
            return "No"
    return "Yes"


def save_progress_excel(df: pd.DataFrame, output_path: Path) -> None:
    df.to_excel(output_path, index=False, engine="openpyxl")


def initialize_variant_workbook(path: Path, variant_name: str) -> None:
    columns = [
        "sample_id",
        "original_text",
        "improved_prompt",
        "need_anonymization_ground_truth",
        "pred_need_anonymization",
        "model_response",
        "full_model_response",
        "timestamp",
        "inference_time_ms",
    ]

    def _initialize_new_workbook() -> None:
        wb_new = Workbook()
        ws_new = wb_new.active
        ws_new.title = variant_name[:31]
        ws_new.append(columns)
        wb_new.save(path)

    if not path.exists():
        _initialize_new_workbook()
        return

    try:
        wb = load_workbook(path)
    except (InvalidFileException, zipfile.BadZipFile, OSError) as exc:
        LOGGER.warning("Prediction workbook %s is invalid (%s); recreating.", path, exc)
        try:
            path.unlink(missing_ok=True)
        except OSError as unlink_err:
            LOGGER.warning("Failed to remove corrupted workbook %s: %s", path, unlink_err)
        _initialize_new_workbook()
        return

    if variant_name[:31] not in wb.sheetnames:
        ws = wb.create_sheet(variant_name[:31])
        ws.append(columns)
        wb.save(path)


def append_record_to_workbook(record: Dict[str, Any], path: Path, variant_name: str) -> None:
    wb = load_workbook(path)
    sheet = variant_name[:31]
    if sheet not in wb.sheetnames:
        ws = wb.create_sheet(sheet)
        ws.append([
            "sample_id",
            "original_text",
            "improved_prompt",
            "need_anonymization_ground_truth",
            "pred_need_anonymization",
            "model_response",
            "full_model_response",
            "timestamp",
            "inference_time_ms",
        ])
    ws = wb[sheet]
    ws.append([
        record.get("sample_id"),
        record.get("original_text", ""),
        record.get("improved_prompt", ""),
        record.get("need_anonymization_ground_truth", ""),
        record.get("pred_need_anonymization", ""),
        record.get("model_response", ""),
        record.get("full_model_response", ""),
        record.get("timestamp", ""),
        record.get("inference_time_ms", 0.0),
    ])
    wb.save(path)


def find_gguf_variants(gguf_dir: Path) -> Dict[str, Path]:
    variants: Dict[str, Path] = {}
    if not gguf_dir.exists():
        return variants
    for entry in sorted(gguf_dir.iterdir()):
        if entry.is_dir():
            files = list(entry.glob("*.gguf"))
            if files:
                variants[entry.name] = files[0]
        elif entry.suffix == ".gguf":
            variants[entry.stem] = entry
    return variants


def parse_variant_list(raw: str) -> List[str]:
    if not raw:
        return []
    return [item.strip() for item in raw.split(",") if item.strip()]


def sanitize_max_samples(value: Optional[str]) -> Optional[int]:
    if value is None:
        return None
    lower = value.lower() if isinstance(value, str) else value
    if isinstance(lower, str):
        if lower in {"none", "all", ""}:
            return None
        if lower.isdigit():
            return int(lower)
    if isinstance(value, int):
        return value
    raise ValueError(f"Unsupported --max-samples value: {value}")


def generate_prediction_gguf(
    llm: Llama,
    prompt: str,
    max_new_tokens: int,
    temperature: float,
    top_p: float,
    max_retries: int,
) -> Tuple[str, float]:
    for attempt in range(1, max_retries + 1):
        try:
            start = time.time()
            response = llm(
                prompt,
                max_tokens=max_new_tokens,
                temperature=temperature,
                top_p=top_p,
                stop=["<start_of_turn>user"],
            )
            elapsed = time.time() - start
            text = response["choices"][0]["text"].strip()
            text = text.split("<start_of_turn>user")[0]
            text = text.replace("<end_of_turn>", "").strip()
            return text, elapsed * 1000.0
        except Exception as exc:  # pragma: no cover - llama.cpp runtime errors
            LOGGER.warning("Generation failed (attempt %d/%d): %s", attempt, max_retries, exc)
            time.sleep(1.0)
    return "[ERROR: Generation failed]", 0.0


def compute_classification_metrics(df: pd.DataFrame) -> Dict[str, Any]:
    true_labels = df["need_anonymization_ground_truth"].astype(str).str.strip()
    pred_labels = df["pred_need_anonymization"].astype(str).str.strip()
    valid_mask = pred_labels != "Error"
    valid_true = true_labels[valid_mask]
    valid_pred = pred_labels[valid_mask]
    if len(valid_true) == 0:
        return {"error": "No valid predictions"}
    accuracy = accuracy_score(valid_true, valid_pred)
    precision, recall, f1, _ = precision_recall_fscore_support(
        valid_true, valid_pred, average="weighted", zero_division=0
    )
    cm = confusion_matrix(valid_true, valid_pred)
    return {
        "accuracy": float(accuracy),
        "precision": float(precision),
        "recall": float(recall),
        "f1_score": float(f1),
        "valid_predictions": int(len(valid_true)),
        "total_predictions": int(len(df)),
        "error_predictions": int(len(df) - len(valid_true)),
        "confusion_matrix": cm.tolist(),
    }


def compute_text_quality_metrics(df: pd.DataFrame) -> Dict[str, float]:
    ref_col = "improved_prompt" if "improved_prompt" in df.columns else "original_text"
    valid_mask = df[ref_col].notna() & df["full_model_response"].notna()
    references = df[valid_mask][ref_col].tolist()
    candidates = df[valid_mask]["full_model_response"].tolist()
    if not references or not candidates:
        return {"error": "No valid text pairs"}
    try:
        ref_tokens = [[ref.split()] for ref in references]
        cand_tokens = [cand.split() for cand in candidates]
        smoothie = SmoothingFunction().method4
        bleu_score = corpus_bleu(ref_tokens, cand_tokens, smoothing_function=smoothie)
    except Exception as exc:  # pragma: no cover - nltk errors
        LOGGER.warning("BLEU computation failed: %s", exc)
        bleu_score = 0.0
    try:
        scorer = rouge_scorer.RougeScorer(["rouge1", "rouge2", "rougeL"], use_stemmer=True)
        rouge_vals = [scorer.score(ref, cand) for ref, cand in zip(references, candidates)]
        avg_rouge1 = float(np.mean([scores["rouge1"].fmeasure for scores in rouge_vals]))
        avg_rouge2 = float(np.mean([scores["rouge2"].fmeasure for scores in rouge_vals]))
        avg_rougeL = float(np.mean([scores["rougeL"].fmeasure for scores in rouge_vals]))
    except Exception as exc:  # pragma: no cover - rouge errors
        LOGGER.warning("ROUGE computation failed: %s", exc)
        avg_rouge1 = avg_rouge2 = avg_rougeL = 0.0
    return {
        "bleu_score": float(bleu_score),
        "rouge1_f": avg_rouge1,
        "rouge2_f": avg_rouge2,
        "rougeL_f": avg_rougeL,
        "evaluated_samples": int(len(references)),
    }


def prepare_variant_output_dirs(base_dir: Path, variant_name: str) -> Dict[str, Path]:
    variant_dir = base_dir / variant_name
    variant_dir.mkdir(parents=True, exist_ok=True)
    return {
        "variant_dir": variant_dir,
        "progress_xlsx": variant_dir / f"{variant_name}_progress.xlsx",
        "final_xlsx": variant_dir / f"{variant_name}_final_results.xlsx",
        "responses_jsonl": variant_dir / f"{variant_name}_responses.jsonl",
    }


def _load_existing_records(progress_path: Path) -> List[Dict[str, Any]]:
    if not progress_path.exists():
        return []
    try:
        df = pd.read_excel(progress_path)
    except Exception as exc:  # pragma: no cover - corrupted workbook
        LOGGER.warning("Failed to read progress workbook %s: %s", progress_path, exc)
        return []
    records = df.to_dict("records")
    for rec in records:
        sample_id = rec.get("sample_id")
        if sample_id is not None:
            try:
                rec["sample_id"] = int(sample_id)
            except (TypeError, ValueError):  # pragma: no cover - malformed values
                rec["sample_id"] = sample_id
    return records


def _load_final_results(final_path: Path) -> Optional[pd.DataFrame]:
    if not final_path.exists():
        return None
    try:
        df = pd.read_excel(final_path)
    except Exception as exc:  # pragma: no cover - corrupted workbook
        LOGGER.warning("Failed to read final results workbook %s: %s", final_path, exc)
        return None
    if "sample_id" in df.columns:
        df["sample_id"] = df["sample_id"].apply(lambda x: int(x) if pd.notna(x) else x)
    return df


def _build_variant_metrics(results_df: pd.DataFrame, variant_name: str, model_path: Path) -> Dict[str, Any]:
    timing = {
        "avg_inference_time_ms": float(results_df["inference_time_ms"].mean()) if not results_df.empty else 0.0,
        "min_inference_time_ms": float(results_df["inference_time_ms"].min()) if not results_df.empty else 0.0,
        "max_inference_time_ms": float(results_df["inference_time_ms"].max()) if not results_df.empty else 0.0,
        "median_inference_time_ms": float(results_df["inference_time_ms"].median()) if not results_df.empty else 0.0,
        "total_samples": int(len(results_df)),
    }
    return {
        "classification": compute_classification_metrics(results_df),
        "text_quality": compute_text_quality_metrics(results_df),
        "timing": timing,
        "variant": variant_name,
        "model_path": str(model_path),
    }


def evaluate_variant(
    variant_name: str,
    model_path: Path,
    test_df: pd.DataFrame,
    args: argparse.Namespace,
    workbook_path: Path,
) -> Tuple[pd.DataFrame, Dict[str, Any]]:
    LOGGER.info("Loading GGUF variant %s from %s", variant_name, model_path)
    llm = Llama(
        model_path=str(model_path),
        n_ctx=args.n_ctx,
        n_threads=args.n_threads,
        n_gpu_layers=args.n_gpu_layers,
        main_gpu=args.main_gpu,
        seed=args.seed,
        verbose=False,
    )
    eval_df = test_df
    outputs = prepare_variant_output_dirs(args.output_dir, variant_name)
    expected_samples = len(eval_df)

    final_df = _load_final_results(outputs["final_xlsx"])
    if final_df is not None and len(final_df) >= expected_samples:
        LOGGER.info(
            "Variant %s already completed (%d/%d samples); reusing cached results",
            variant_name,
            len(final_df),
            expected_samples,
        )
        return final_df, _build_variant_metrics(final_df, variant_name, model_path)

    existing_records: List[Dict[str, Any]] = []
    if final_df is not None and len(final_df) < expected_samples:
        LOGGER.info(
            "Variant %s final workbook has %d/%d samples; resuming to finish",
            variant_name,
            len(final_df),
            expected_samples,
        )
        existing_records = final_df.to_dict("records")
    else:
        existing_records = _load_existing_records(outputs["progress_xlsx"])
        if existing_records:
            LOGGER.info(
                "Variant %s progress workbook has %d/%d samples; resuming",
                variant_name,
                len(existing_records),
                expected_samples,
            )

    results: List[Dict[str, Any]] = list(existing_records)
    processed_ids = {rec.get("sample_id") for rec in existing_records if rec.get("sample_id") is not None}
    processed_count = len(processed_ids)

    for idx, row in tqdm(eval_df.iterrows(), total=len(eval_df), desc=f"{variant_name} samples"):
        sample_id = int(idx)
        if sample_id in processed_ids:
            continue
        original_text = row.get("Original", row.get("original", ""))
        improved_prompt = row.get("Improved Prompt", row.get("improved_prompt", ""))
        need_gt = row.get("Need Anonymization", row.get("need_anonymization", ""))
        messages = [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": original_text},
        ]
        prompt = format_chat_messages(messages)
        response, inf_time_ms = generate_prediction_gguf(
            llm,
            prompt,
            args.max_new_tokens,
            args.temperature,
            args.top_p,
            args.max_retries,
        )
        pred_need = extract_need_prediction(original_text, response)
        record = {
            "sample_id": sample_id,
            "original_text": original_text,
            "improved_prompt": improved_prompt,
            "need_anonymization_ground_truth": need_gt,
            "pred_need_anonymization": pred_need,
            "model_response": response[:200] if response else "",
            "full_model_response": response,
            "timestamp": time.strftime("%Y-%m-%dT%H:%M:%S"),
            "inference_time_ms": float(inf_time_ms),
        }
        results.append(record)
        processed_ids.add(sample_id)
        processed_count += 1
        save_progress_excel(pd.DataFrame(results), outputs["progress_xlsx"])
        append_record_to_workbook(record, workbook_path, variant_name)
        if processed_count % max(1, args.save_frequency) == 0 or processed_count == expected_samples:
            LOGGER.info("%s: processed %d/%d samples", variant_name, processed_count, expected_samples)
    results_df = pd.DataFrame(results)
    results_df.to_excel(outputs["final_xlsx"], index=False, engine="openpyxl")
    with outputs["responses_jsonl"].open("w", encoding="utf-8") as handle:
        for row in results:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")
    return results_df, _build_variant_metrics(results_df, variant_name, model_path)


def main() -> None:
    args = parse_args()
    configure_logging(args.log_level)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    max_samples = sanitize_max_samples(args.max_samples)
    LOGGER.info("Loading testing dataset from %s", args.test_file)
    test_df = pd.read_excel(args.test_file)
    if max_samples:
        test_df = test_df.head(max_samples).reset_index(drop=True)
        LOGGER.info("Limiting evaluation to first %d samples", len(test_df))
    LOGGER.info("Discovered %d total samples", len(test_df))
    variants = find_gguf_variants(args.gguf_dir)
    include = parse_variant_list(args.include_variants)
    skip = set(parse_variant_list(args.skip_variants))
    if include:
        variants = {name: path for name, path in variants.items() if name in include}
    if skip:
        variants = {name: path for name, path in variants.items() if name not in skip}
    if not variants:
        raise SystemExit("No GGUF variants found after applying include/skip filters")
    workbook_path = args.output_dir / "predictions_by_variant.xlsx"
    for variant in variants:
        initialize_variant_workbook(workbook_path, variant)
    all_metrics: Dict[str, Dict[str, Any]] = {}
    for variant_name, model_path in variants.items():
        _, metrics = evaluate_variant(variant_name, model_path, test_df, args, workbook_path)
        all_metrics[variant_name] = metrics
    metrics_path = args.output_dir / "lora_model2_gguf_metrics.json"
    with metrics_path.open("w", encoding="utf-8") as handle:
        json.dump(all_metrics, handle, indent=2)
    LOGGER.info("Saved metrics summary to %s", metrics_path)
    LOGGER.info("Evaluation complete for variants: %s", ", ".join(all_metrics.keys()))


if __name__ == "__main__":
    main()
