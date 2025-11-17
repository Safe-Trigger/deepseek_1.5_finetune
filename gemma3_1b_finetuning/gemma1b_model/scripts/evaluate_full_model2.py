#!/usr/bin/env python3
"""Evaluate the fully fine-tuned Gemma3 Method2 Model2 (HF checkpoint) on the testing dataset."""

from __future__ import annotations

import argparse
import json
import logging
import re
import time
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List

import numpy as np
import pandas as pd
import torch
from nltk.translate.bleu_score import SmoothingFunction, corpus_bleu
from rouge_score import rouge_scorer
from sklearn.metrics import accuracy_score, confusion_matrix, precision_recall_fscore_support
from tqdm import tqdm
from transformers import AutoModelForCausalLM, AutoTokenizer

LOGGER = logging.getLogger("full_model2_hf_eval")

SYSTEM_PROMPT = (
    "You are an anonymization assistant. First detect whether the text contains personally identifiable "
    "or sensitive information. If none is present, return the original text unchanged. If PII is present, "
    "anonymize using only one or more of these techniques: Generalization, Masking, Pseudonymization. Choose "
    "technique(s) based on context and privacy/utility tradeoff; do not invent facts. Output ONLY the anonymized "
    "text, without any explanations or labels."
)


def configure_logging(level: str) -> None:
    logging.basicConfig(
        level=getattr(logging, level.upper(), logging.INFO),
        format="%(asctime)s - %(name)s - %(levelname)s - %(message)s",
    )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--model-path",
        type=Path,
        default=Path("models/finetuned/gemma3_method2_model2"),
        help="Path to the fully fine-tuned HF checkpoint",
    )
    parser.add_argument(
        "--test-file",
        type=Path,
        default=Path("dataset/testing/testing_dataset.xlsx"),
        help="Testing dataset Excel file",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("reports/model2_full_hf_evaluation"),
        help="Directory to save evaluation artifacts",
    )
    parser.add_argument(
        "--max-samples",
        type=str,
        default=None,
        help="Limit evaluation to the first N samples (int) or 'None'/'all' for full dataset",
    )
    parser.add_argument("--max-new-tokens", type=int, default=1024, help="Maximum generation length")
    parser.add_argument("--temperature", type=float, default=0.0, help="Sampling temperature")
    parser.add_argument("--top-p", type=float, default=0.95, help="Top-p nucleus sampling threshold")
    parser.add_argument("--batch-size", type=int, default=4, help="Number of samples to build per GPU batch")
    parser.add_argument(
        "--device",
        type=str,
        default="cuda",
        help="Device for inference (e.g., 'cuda', 'cuda:0', 'cpu', 'auto')",
    )
    parser.add_argument("--log-level", type=str, default="INFO", choices=["DEBUG", "INFO", "WARNING", "ERROR"])
    parser.add_argument("--save-frequency", type=int, default=10, help="How often to log progress updates")
    parser.add_argument(
        "--repetition-penalty",
        type=float,
        default=1.1,
        help="Repetition penalty applied during generation",
    )
    return parser.parse_args()


def sanitize_max_samples(raw_value: str | None) -> int | None:
    if raw_value is None:
        return None
    lower = raw_value.lower()
    if lower in {"none", "all", ""}:
        return None
    if lower.isdigit():
        return int(lower)
    raise ValueError(f"Unsupported value for --max-samples: {raw_value}")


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


def save_progress_excel(df: pd.DataFrame, path: Path) -> None:
    df.to_excel(path, index=False, engine="openpyxl")


def load_model_and_tokenizer(model_path: Path, device: str) -> tuple[Any, Any]:
    LOGGER.info("Loading full HF model from %s", model_path)
    torch_dtype = torch.bfloat16 if torch.cuda.is_available() and torch.cuda.is_bf16_supported() else torch.float16
    tokenizer = AutoTokenizer.from_pretrained(model_path)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    model = AutoModelForCausalLM.from_pretrained(
        model_path,
        torch_dtype=torch_dtype,
        device_map=device,
        trust_remote_code=True,
    )
    model.eval()
    LOGGER.info("Model loaded (dtype=%s, device=%s)", torch_dtype, device)
    return model, tokenizer


def _build_prompt(tokenizer, original_text: str) -> str:
    messages = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": original_text},
    ]
    return tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)


def generate_batch_predictions(
    model,
    tokenizer,
    original_texts: List[str],
    max_new_tokens: int,
    temperature: float,
    top_p: float,
    repetition_penalty: float,
) -> tuple[List[str], List[float]]:
    if not original_texts:
        return [], []

    prompts = [_build_prompt(tokenizer, text) for text in original_texts]
    device = next(model.parameters()).device
    inputs = tokenizer(
        prompts,
        return_tensors="pt",
        padding=True,
        truncation=True,
        max_length=2048,
    ).to(device)

    do_sample = temperature > 0.0
    gen_kwargs: Dict[str, Any] = {
        "max_new_tokens": max_new_tokens,
        "temperature": temperature,
        "do_sample": do_sample,
        "top_p": top_p if do_sample else None,
        "repetition_penalty": repetition_penalty,
        "pad_token_id": tokenizer.eos_token_id,
        "eos_token_id": tokenizer.eos_token_id,
    }

    start = time.time()
    with torch.no_grad():
        outputs = model.generate(**inputs, **{k: v for k, v in gen_kwargs.items() if v is not None})
    elapsed_ms = (time.time() - start) * 1000.0
    per_sample_ms = elapsed_ms / len(original_texts)

    attention_lengths = inputs["attention_mask"].sum(dim=1).tolist()
    responses: List[str] = []
    for idx, output in enumerate(outputs):
        prompt_len = int(attention_lengths[idx])
        response_tokens = output[prompt_len:]
        response = tokenizer.decode(response_tokens, skip_special_tokens=True).strip()
        response = response.replace("<end_of_turn>", "").strip()
        responses.append(response)

    return responses, [per_sample_ms] * len(responses)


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
    except Exception as exc:
        LOGGER.warning("BLEU computation failed: %s", exc)
        bleu_score = 0.0

    try:
        scorer = rouge_scorer.RougeScorer(["rouge1", "rouge2", "rougeL"], use_stemmer=True)
        rouge_vals = [scorer.score(ref, cand) for ref, cand in zip(references, candidates)]
        avg_rouge1 = float(np.mean([scores["rouge1"].fmeasure for scores in rouge_vals]))
        avg_rouge2 = float(np.mean([scores["rouge2"].fmeasure for scores in rouge_vals]))
        avg_rougeL = float(np.mean([scores["rougeL"].fmeasure for scores in rouge_vals]))
    except Exception as exc:
        LOGGER.warning("ROUGE computation failed: %s", exc)
        avg_rouge1 = avg_rouge2 = avg_rougeL = 0.0

    return {
        "bleu_score": float(bleu_score),
        "rouge1_f": avg_rouge1,
        "rouge2_f": avg_rouge2,
        "rougeL_f": avg_rougeL,
        "evaluated_samples": int(len(references)),
    }


def evaluate_dataset(
    model,
    tokenizer,
    test_df: pd.DataFrame,
    output_dir: Path,
    max_samples: int | None,
    save_frequency: int,
    batch_size: int,
    generation_kwargs: Dict[str, Any],
) -> pd.DataFrame:
    if max_samples and max_samples < len(test_df):
        eval_df = test_df.head(max_samples).reset_index(drop=True)
        LOGGER.info("Evaluating first %d samples", len(eval_df))
    else:
        eval_df = test_df.reset_index(drop=True)
        LOGGER.info("Evaluating all %d samples", len(eval_df))

    progress_path = output_dir / "full_model_testing_results.xlsx"
    results: List[Dict[str, Any]] = []
    start_time = time.time()

    total_samples = len(eval_df)
    processed = 0

    for batch_start in tqdm(range(0, total_samples, batch_size), desc="HF batches"):
        batch_df = eval_df.iloc[batch_start : batch_start + batch_size]
        batch_rows = list(batch_df.iterrows())
        original_texts = [row.get("Original", row.get("original", "")) for _, row in batch_rows]

        responses, inference_times = generate_batch_predictions(
            model,
            tokenizer,
            original_texts,
            generation_kwargs["max_new_tokens"],
            generation_kwargs["temperature"],
            generation_kwargs["top_p"],
            generation_kwargs["repetition_penalty"],
        )

        for offset, ((_, row), response, inference_time_ms) in enumerate(zip(batch_rows, responses, inference_times)):
            sample_id = batch_start + offset
            original_text = row.get("Original", row.get("original", ""))
            need_gt = row.get("Need Anonymization", row.get("need_anonymization", ""))
            improved_prompt = row.get("Improved Prompt", row.get("improved_prompt", ""))
            pred_need = extract_need_prediction(original_text, response)

            record = {
                "sample_id": sample_id,
                "original_text": original_text[:100] if original_text else "",
                "improved_prompt": improved_prompt,
                "need_anonymization_ground_truth": need_gt,
                "pred_need_anonymization": pred_need,
                "model_response": response[:200] if response else "",
                "full_model_response": response,
                "timestamp": datetime.now().isoformat(),
                "inference_time_ms": float(inference_time_ms),
            }
            results.append(record)
            processed += 1

            save_progress_excel(pd.DataFrame(results), progress_path)

            if processed % max(1, save_frequency) == 0 or processed == total_samples:
                elapsed = time.time() - start_time
                samples_per_sec = processed / elapsed if elapsed > 0 else 0.0
                remaining = total_samples - processed
                eta_mins = (remaining / samples_per_sec) / 60 if samples_per_sec > 0 else float("inf")
                LOGGER.info(
                    "Progress %d/%d | %.2f samples/s | ETA %.1f mins",
                    processed,
                    total_samples,
                    samples_per_sec,
                    eta_mins,
                )

    return pd.DataFrame(results)


def main() -> None:
    args = parse_args()
    configure_logging(args.log_level)
    args.output_dir.mkdir(parents=True, exist_ok=True)

    try:
        max_samples = sanitize_max_samples(args.max_samples)
    except ValueError as exc:
        raise SystemExit(str(exc))

    LOGGER.info("Loading test dataset from %s", args.test_file)
    test_df = pd.read_excel(args.test_file)
    LOGGER.info("Loaded %d samples", len(test_df))

    try:
        model, tokenizer = load_model_and_tokenizer(args.model_path, args.device)
    except Exception as exc:  # pragma: no cover - friendly error handling
        LOGGER.error("Failed to load model/tokenizer: %s", exc)
        raise SystemExit(1)

    generation_kwargs = {
        "max_new_tokens": args.max_new_tokens,
        "temperature": args.temperature,
        "top_p": args.top_p,
        "repetition_penalty": args.repetition_penalty,
    }

    LOGGER.info(
        "Starting evaluation with parameters: %s | batch_size=%d",
        generation_kwargs,
        args.batch_size,
    )
    results_df = evaluate_dataset(
        model,
        tokenizer,
        test_df,
        args.output_dir,
        max_samples,
        args.save_frequency,
        args.batch_size,
        generation_kwargs,
    )

    final_xlsx = args.output_dir / "final_full_model_results.xlsx"
    results_df.to_excel(final_xlsx, index=False, engine="openpyxl")
    LOGGER.info("Saved final spreadsheet to %s", final_xlsx)

    responses_jsonl = args.output_dir / "full_model_responses.jsonl"
    with responses_jsonl.open("w", encoding="utf-8") as handle:
        for record in results_df.to_dict("records"):
            handle.write(json.dumps(record, ensure_ascii=False) + "\n")
    LOGGER.info("Saved detailed responses to %s", responses_jsonl)

    LOGGER.info("Computing metrics ...")
    class_metrics = compute_classification_metrics(results_df)
    text_metrics = compute_text_quality_metrics(results_df)
    timing_metrics = {
        "avg_inference_time_ms": float(results_df["inference_time_ms"].mean()) if not results_df.empty else 0.0,
        "median_inference_time_ms": float(results_df["inference_time_ms"].median()) if not results_df.empty else 0.0,
        "min_inference_time_ms": float(results_df["inference_time_ms"].min()) if not results_df.empty else 0.0,
        "max_inference_time_ms": float(results_df["inference_time_ms"].max()) if not results_df.empty else 0.0,
        "total_samples": int(len(results_df)),
    }

    metrics = {
        "classification": class_metrics,
        "text_quality": text_metrics,
        "timing": timing_metrics,
        "evaluation_info": {
            "model_path": str(args.model_path),
            "test_file": str(args.test_file),
            "timestamp": datetime.now().isoformat(),
            "generation": generation_kwargs,
        },
    }
    metrics_path = args.output_dir / "model2_full_hf_metrics.json"
    with metrics_path.open("w", encoding="utf-8") as handle:
        json.dump(metrics, handle, indent=2)
    LOGGER.info("Metrics saved to %s", metrics_path)
    LOGGER.info("Evaluation complete")


if __name__ == "__main__":
    main()
