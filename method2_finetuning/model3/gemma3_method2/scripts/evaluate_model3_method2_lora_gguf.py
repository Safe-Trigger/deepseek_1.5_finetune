#!/usr/bin/env python3
"""Evaluate every Gemma-3 Method 2 / Model 3 LoRA GGUF variant."""
from __future__ import annotations

import argparse
import json
import logging
import time
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, List, Tuple

import matplotlib.pyplot as plt
import pandas as pd
from llama_cpp import Llama
from transformers import AutoTokenizer

from evaluate_model3_method2 import (
    PREDICTION_COLUMNS,
    append_record_to_workbook,
    evaluate,
    initialize_prediction_workbook,
    load_testing_rows,
    parse_json_field,
    plot_confusion_matrix,
    plot_metrics,
    prepare_messages,
)

LOGGER = logging.getLogger("evaluate_model3_method2_lora_gguf")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--excel-path",
        type=Path,
        default=Path("dataset/testing/testing_dataset.xlsx"),
        help="Testing workbook containing evaluation rows.",
    )
    parser.add_argument("--sheet", type=str, default="Sheet1", help="Worksheet name to evaluate.")
    parser.add_argument("--max-samples", type=int, default=0, help="Process only the first N rows (0 = all).")
    parser.add_argument(
        "--gguf-dir",
        type=Path,
        default=Path("models/inference/gemma3_method2_model3/gguf"),
        help="Directory containing GGUF variants to evaluate.",
    )
    parser.add_argument(
        "--tokenizer-path",
        type=Path,
        default=Path("models/finetuned/gemma3_method2_model3_lora/best_model"),
        help="Tokenizer/checkpoint that hosts the chat template.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("reports/method3_lora_gguf_evaluation"),
        help="Directory where predictions, metrics, and plots will be written.",
    )
    parser.add_argument(
        "--variants",
        type=str,
        default="",
        help="Optional comma-separated list of variants to evaluate (defaults to all GGUF folders).",
    )
    parser.add_argument("--max-new-tokens", type=int, default=512)
    parser.add_argument("--temperature", type=float, default=0.2)
    parser.add_argument("--top-p", type=float, default=0.95)
    parser.add_argument("--n-ctx", type=int, default=2048)
    parser.add_argument("--n-threads", type=int, default=8)
    parser.add_argument("--n-gpu-layers", type=int, default=-1)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--log-interval",
        type=int,
        default=50,
        help="How many rows to process between INFO logs while scoring a variant.",
    )
    parser.add_argument("--log-level", type=str, default="INFO", choices=["DEBUG", "INFO", "WARNING", "ERROR"])
    return parser.parse_args()


def find_gguf_variants(gguf_dir: Path) -> Dict[str, Path]:
    variants: Dict[str, Path] = {}
    if not gguf_dir.exists():
        raise SystemExit(f"GGUF directory not found: {gguf_dir}")

    for child in sorted(gguf_dir.iterdir()):
        if not child.is_dir() or child.name.startswith("_"):
            continue
        gguf_files = list(child.glob("*.gguf"))
        if gguf_files:
            variants[child.name] = gguf_files[0]
    if not variants:
        raise SystemExit(f"No GGUF files discovered under {gguf_dir}")
    return variants


def _dedupe_leading_bos(prompt: str, tokenizer) -> str:
    bos = tokenizer.bos_token or ""
    if bos:
        double = bos + bos
        while prompt.startswith(double):
            prompt = prompt[len(bos) :]
    return prompt


def apply_chat_template(tokenizer, messages: List[Dict[str, str]]) -> str:
    try:
        prompt = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        return _dedupe_leading_bos(prompt, tokenizer)
    except Exception as exc:  # pragma: no cover - defensive
        LOGGER.warning("Falling back to simple prompt builder: %s", exc)
        parts: List[str] = []
        bos = tokenizer.bos_token or ""
        if bos:
            parts.append(bos)
        for msg in messages:
            role = msg.get("role", "user")
            if role == "assistant":
                role = "model"
            parts.append(f"<start_of_turn>{role}\n{msg.get('content', '').strip()}<end_of_turn>\n")
        parts.append("<start_of_turn>model\n")
        return _dedupe_leading_bos("".join(parts), tokenizer)


def generate_with_retry(
    llm: Llama,
    prompt: str,
    max_tokens: int,
    temperature: float,
    top_p: float,
    max_retries: int = 4,
) -> Tuple[str, float]:
    start = time.time()
    cur_tokens = max_tokens
    cur_temp = max(temperature, 0.1)
    cur_top_p = min(max(top_p, 0.8), 0.99)
    text = ""

    for attempt in range(max_retries):
        try:
            response = llm(
                prompt,
                max_tokens=cur_tokens,
                temperature=cur_temp,
                top_p=cur_top_p,
                stop=["<start_of_turn>"],
                echo=False,
            )
            candidate = response["choices"][0]["text"].strip()
            if candidate:
                text = candidate
                break
            cur_tokens = int(cur_tokens * 1.5)
            cur_temp = min(cur_temp + 0.1, 0.9)
        except Exception as exc:  # pragma: no cover - runtime guard
            LOGGER.warning("Generation attempt %d failed: %s", attempt + 1, exc)
            cur_tokens = int(cur_tokens * 1.5)
            cur_temp = min(cur_temp + 0.1, 0.9)
    latency = time.time() - start
    return text, latency


def evaluate_variant(
    variant_name: str,
    gguf_path: Path,
    df: pd.DataFrame,
    tokenizer,
    args: argparse.Namespace,
    output_root: Path,
) -> Tuple[Dict[str, float], float]:
    LOGGER.info("Evaluating variant %s (%s)", variant_name, gguf_path)
    variant_dir = output_root / variant_name
    variant_dir.mkdir(parents=True, exist_ok=True)
    excel_path = variant_dir / "predictions.xlsx"
    if excel_path.exists():
        excel_path.unlink()
    initialize_prediction_workbook(excel_path, PREDICTION_COLUMNS)

    llm = Llama(
        model_path=str(gguf_path),
        n_ctx=args.n_ctx,
        n_gpu_layers=args.n_gpu_layers,
        n_threads=args.n_threads,
        seed=args.seed,
        verbose=False,
    )

    total_rows = len(df)
    LOGGER.info(
        "Variant %s: starting inference over %d rows (log interval=%d)",
        variant_name,
        total_rows,
        max(1, args.log_interval),
    )

    records: List[Dict[str, Any]] = []
    latencies: List[float] = []
    for idx, (_, row) in enumerate(df.iterrows(), start=1):
        original = str(row.get("Original", "") or "").strip()
        anonymized = str(row.get("Improved Prompt", "") or "").strip()
        ground_truth = parse_json_field(row.get("Output", ""))
        technique = str(row.get("Anonymization Technique", "") or "").strip()

        messages = prepare_messages(original, anonymized)
        prompt = apply_chat_template(tokenizer, messages)
        prediction_text, latency = generate_with_retry(
            llm,
            prompt,
            max_tokens=args.max_new_tokens,
            temperature=args.temperature,
            top_p=args.top_p,
        )
        latencies.append(latency)
        try:
            prediction_json = json.loads(prediction_text)
        except json.JSONDecodeError:
            prediction_json = parse_json_field(prediction_text)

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
        records.append(record)
        append_record_to_workbook(record, excel_path)

        log_interval = max(1, args.log_interval)
        if idx % log_interval == 0 or idx == total_rows:
            LOGGER.info("[%s] Processed %d/%d rows", variant_name, idx, total_rows)

    metrics, confusion = evaluate(records)
    avg_latency = float(sum(latencies) / len(latencies)) if latencies else 0.0
    metrics_path = variant_dir / "metrics.json"
    with metrics_path.open("w", encoding="utf-8") as fp:
        json.dump({**metrics, "avg_latency": avg_latency, "technique_confusion": confusion}, fp, indent=2)

    plot_metrics(metrics, variant_dir / "metrics.png")
    plot_confusion_matrix(confusion, variant_dir / "technique_confusion.png")

    metrics_df = pd.DataFrame([{**metrics, "avg_latency": avg_latency}])
    metrics_df.to_excel(variant_dir / "metrics.xlsx", index=False)

    LOGGER.info(
        "Variant %s complete: F1=%.3f TechniqueAcc=%.3f AvgLatency=%.2fs",
        variant_name,
        metrics.get("f1", 0.0),
        metrics.get("technique_accuracy", 0.0),
        avg_latency,
    )
    return metrics, avg_latency


def plot_variant_comparison(metrics_map: Dict[str, Dict[str, float]], output_path: Path, metric_keys: List[str]):
    if not metrics_map:
        return
    variants = list(metrics_map.keys())
    values = [[metrics_map[v].get(k, 0.0) for v in variants] for k in metric_keys]
    x = range(len(variants))

    plt.figure(figsize=(18, 6))
    width = 0.1
    for idx, key in enumerate(metric_keys):
        offsets = [val + (idx - len(metric_keys) / 2) * width for val in x]
        plt.bar([val + idx * width for val in x], values[idx], width=width, label=key)
    plt.xticks([val + width for val in x], variants, rotation=35, ha="right")
    plt.ylim(0, 1)
    plt.ylabel("Score")
    plt.title("GGUF Variant Metric Comparison")
    plt.legend()
    plt.tight_layout()
    plt.savefig(output_path, dpi=200)
    plt.close()


def plot_latency(latencies: Dict[str, float], output_path: Path):
    if not latencies:
        return
    variants = list(latencies.keys())
    values = [latencies[v] for v in variants]
    plt.figure(figsize=(10, 5))
    plt.bar(variants, values, color="#6a5acd")
    plt.ylabel("Seconds / sample")
    plt.title("Average Inference Latency per GGUF Variant")
    plt.xticks(rotation=35, ha="right")
    plt.tight_layout()
    plt.savefig(output_path, dpi=200)
    plt.close()


def main() -> None:
    args = parse_args()
    logging.basicConfig(level=getattr(logging, args.log_level.upper()), format="%(levelname)s: %(message)s")

    df = load_testing_rows(args.excel_path, args.sheet, args.max_samples)
    tokenizer = AutoTokenizer.from_pretrained(args.tokenizer_path, trust_remote_code=True)
    tokenizer.padding_side = "left"
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    variants = find_gguf_variants(args.gguf_dir)
    if args.variants:
        requested = {v.strip() for v in args.variants.split(",") if v.strip()}
        variants = {name: path for name, path in variants.items() if name in requested}
        if not variants:
            raise SystemExit("No GGUF variants matched the provided --variants list.")

    output_dir = args.output_dir
    output_dir.mkdir(parents=True, exist_ok=True)

    metrics_by_variant: Dict[str, Dict[str, float]] = {}
    latency_by_variant: Dict[str, float] = {}

    for name, path in variants.items():
        metrics, avg_latency = evaluate_variant(name, path, df, tokenizer, args, output_dir)
        metrics_by_variant[name] = metrics
        latency_by_variant[name] = avg_latency

    if not metrics_by_variant:
        LOGGER.warning("No metrics collected; exiting.")
        return

    metrics_table = pd.DataFrame.from_dict(metrics_by_variant, orient="index")
    metrics_table["avg_latency"] = pd.Series(latency_by_variant)
    metrics_table.sort_index(inplace=True)
    metrics_table.to_excel(output_dir / "metrics_summary.xlsx")
    metrics_table.to_json(output_dir / "metrics_summary.json", orient="index", indent=2)

    plot_variant_comparison(
        metrics_by_variant,
        output_dir / "metrics_comparison.png",
        ["precision", "recall", "f1", "technique_accuracy", "exact_match"],
    )
    plot_latency(latency_by_variant, output_dir / "latency_comparison.png")
    LOGGER.info("Evaluation complete. Artifacts saved in %s", output_dir)


if __name__ == "__main__":
    main()
