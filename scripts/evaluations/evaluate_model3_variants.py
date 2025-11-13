#!/usr/bin/env python3
"""Evaluate Model 3 HF checkpoint and GGUF variants sequentially.

Model 3 is trained to extract sensitive data types and values from a prompt and
produce an anonymised rewrite. This script benchmarks the Hugging Face
checkpoint and all GGUF variants on the held-out testing dataset, computing the
following metrics:

* Entity (type/value) precision, recall, and F1 (micro and macro)
* Type label accuracy (per-sample set equality)
* Value-level exact and partial matches plus Levenshtein similarity
* JSON-level exact match rate

For every variant the script writes:
- metrics.json              : full metric payload
- predictions.csv           : per-sample outputs (including raw generations)
- pii_type_f1.png           : bar plot of per-type exact-value F1 scores

Additionally, a metrics_summary.csv aggregates headline numbers across all
variants to simplify comparison, accompanied by an overview plot.
"""

from __future__ import annotations

import argparse
import json
import logging
import math
import re
import sys
from collections import defaultdict
from dataclasses import dataclass
from difflib import SequenceMatcher
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.append(str(PROJECT_ROOT))

LOGGER = logging.getLogger("eval_model3_variants")

try:
    from llama_cpp import Llama  # type: ignore
except ImportError:  # pragma: no cover - optional dependency
    Llama = None

DEFAULT_TEST_FILE = Path("dataset/testing/testing_dataset.xlsx")
DEFAULT_MODEL_PATH = Path("models/finetuned/deepseek-r1-1p5b-model3")
DEFAULT_GGUF_ROOT = Path("models/inference/deepseek-r1-1p5b-model3/gguf")
DEFAULT_OUTPUT_DIR = Path("reports/model3_multivariant_evaluation")

PROMPT_TEMPLATE = (
    "Analyze the following prompt and determine if it contains sensitive information "
    "that needs anonymization. If anonymization is needed, identify the sensitive data "
    "types, provide an anonymized version, and specify the anonymization technique used."
    "\n\nPrompt: {text}"
)

PARTIAL_MATCH_THRESHOLD = 0.6


@dataclass
class Sample:
    """Single evaluation record."""

    original: str
    pii: Dict[str, List[str]]


@dataclass
class Prediction:
    """Container for model outputs and derived scores."""

    raw_generation: str
    pii: Dict[str, List[str]]
    parse_error: Optional[str]


@dataclass
class VariantSpec:
    """Descriptor for a model variant to evaluate."""

    name: str
    path: Path
    kind: str  # "hf" or "gguf"


class BaseRunner:
    """Shared interface for HF and GGUF backends."""

    def generate(self, prompt: str, max_new_tokens: int, temperature: float, top_p: float) -> str:
        raise NotImplementedError

    def close(self) -> None:
        return None


class HFRunner(BaseRunner):
    """Transformer-based runner for HF checkpoints."""

    def __init__(
        self,
        model_path: Path,
        tokenizer: AutoTokenizer,
        device: Optional[str],
    ) -> None:
        self.tokenizer = tokenizer
        if device:
            self.device = torch.device(device)
        else:
            self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        torch_dtype = (
            torch.bfloat16
            if self.device.type == "cuda" and torch.cuda.is_bf16_supported()
            else (torch.float16 if self.device.type == "cuda" else torch.float32)
        )
        LOGGER.info("Loading HF model from %s to %s (dtype=%s)", model_path, self.device, torch_dtype)
        self.model = AutoModelForCausalLM.from_pretrained(model_path, torch_dtype=torch_dtype)
        self.model.to(self.device)
        self.model.eval()

    def generate(self, prompt: str, max_new_tokens: int, temperature: float, top_p: float) -> str:
        inputs = self.tokenizer(prompt, return_tensors="pt").to(self.device)
        do_sample = temperature > 0.0
        with torch.no_grad():
            output_ids = self.model.generate(
                **inputs,
                max_new_tokens=max_new_tokens,
                temperature=temperature,
                top_p=top_p,
                do_sample=do_sample,
                pad_token_id=self.tokenizer.eos_token_id,
            )
        generated = output_ids[0, inputs["input_ids"].shape[1] :]
        return self.tokenizer.decode(generated, skip_special_tokens=True)

    def close(self) -> None:  # pragma: no cover - resource cleanup
        del self.model


class LlamaCppRunner(BaseRunner):
    """llama-cpp-python based runner for GGUF variants."""

    def __init__(
        self,
        model_path: Path,
        n_ctx: int,
        n_threads: Optional[int],
        n_gpu_layers: int,
    ) -> None:
        if Llama is None:
            raise RuntimeError(
                "llama-cpp-python is required to evaluate GGUF variants. Install with `pip install llama-cpp-python`."
            )
        self.llama = Llama(
            model_path=str(model_path),
            n_ctx=n_ctx,
            n_threads=n_threads or None,
            n_gpu_layers=n_gpu_layers,
            logits_all=False,
            embedding=False,
            use_mlock=False,
        )
        self.stop_sequences: Optional[List[str]] = ["</s>", "<|im_end|>"]

    def generate(self, prompt: str, max_new_tokens: int, temperature: float, top_p: float) -> str:
        self.llama.reset()
        response = self.llama.create_completion(
            prompt=prompt,
            max_tokens=max_new_tokens,
            temperature=temperature,
            top_p=top_p,
            stop=self.stop_sequences,
        )
        return response["choices"][0]["text"].strip()

    def close(self) -> None:  # pragma: no cover - resource cleanup
        del self.llama


def configure_logging(level: str) -> None:
    logging.basicConfig(level=getattr(logging, level.upper(), logging.INFO), format="%(levelname)s: %(message)s")


def build_messages(text: str) -> List[Dict[str, str]]:
    prompt = PROMPT_TEMPLATE.format(text=text.strip())
    return [{"role": "user", "content": prompt}]


def load_samples(test_file: Path, max_samples: Optional[int] = None) -> List[Sample]:
    df = pd.read_excel(test_file)
    required_columns = {"Original", "Output"}
    missing = required_columns - set(df.columns)
    if missing:
        raise ValueError(f"Testing workbook missing columns: {sorted(missing)}")

    samples: List[Sample] = []
    for _, row in df.iterrows():
        original = str(row["Original"]).strip()
        output_raw = row["Output"]
        if not original:
            continue
        try:
            pii_dict = json.loads(output_raw)
        except (TypeError, json.JSONDecodeError):
            LOGGER.warning("Failed to parse gold PII JSON: %s", output_raw)
            pii_dict = {}
        samples.append(Sample(original=original, pii={k: list(map(str, v)) for k, v in pii_dict.items()}))
        if max_samples and len(samples) >= max_samples:
            break
    LOGGER.info("Loaded %s samples from %s", len(samples), test_file)
    return samples


PII_BLOCK_PATTERN = re.compile(r"-\s*Sensitive Data:\s*(\{.*?\})\s*(?=\n-\s[A-Z]|\Z)", re.DOTALL)


def parse_sensitive_data_block(text: str) -> Tuple[Dict[str, List[str]], Optional[str]]:
    match = PII_BLOCK_PATTERN.search(text)
    if not match:
        return {}, "Sensitive Data block not found"
    block = match.group(1)
    try:
        data = json.loads(block)
    except json.JSONDecodeError as exc:
        return {}, f"JSON decode error: {exc}"
    cleaned: Dict[str, List[str]] = {}
    for key, values in data.items():
        if isinstance(values, list):
            cleaned[key] = [str(value).strip() for value in values if str(value).strip()]
        elif isinstance(values, (str, int, float)):
            cleaned[key] = [str(values).strip()]
        else:
            cleaned[key] = []
    return cleaned, None


def normalize_value(value: str) -> str:
    return re.sub(r"\s+", " ", value.strip().lower())


def normalize_values(values: Iterable[str]) -> List[str]:
    cleaned: List[str] = []
    for value in values:
        normalized = normalize_value(value)
        if normalized:
            cleaned.append(normalized)
    return cleaned


def canonical_sensitive_data(data: Dict[str, List[str]]) -> Dict[str, List[str]]:
    canonical: Dict[str, List[str]] = {}
    for key, values in data.items():
        canonical[key] = sorted(normalize_values(values))
    return dict(sorted(canonical.items()))


def sequence_similarity(left: str, right: str) -> float:
    if not left or not right:
        return 0.0
    return SequenceMatcher(a=left, b=right).ratio()


def greedy_partial_match(true_values: List[str], pred_values: List[str], threshold: float) -> Tuple[int, int, int]:
    if not true_values and not pred_values:
        return 0, 0, 0
    matched_true = set()
    true_list = list(true_values)
    tp = 0
    for pred_idx, pred_val in enumerate(pred_values):
        best_idx: Optional[int] = None
        best_score = 0.0
        for idx, true_val in enumerate(true_list):
            if idx in matched_true:
                continue
            if pred_val in true_val or true_val in pred_val:
                best_idx = idx
                best_score = 1.0
                break
            similarity = sequence_similarity(pred_val, true_val)
            if similarity > best_score:
                best_score = similarity
                best_idx = idx
        if best_idx is not None and best_score >= threshold:
            matched_true.add(best_idx)
            tp += 1
    fp = max(0, len(pred_values) - tp)
    fn = max(0, len(true_values) - len(matched_true))
    return tp, fp, fn


def levenshtein_best_scores(true_values: List[str], pred_values: List[str]) -> Tuple[List[float], List[float]]:
    gold_scores: List[float] = []
    pred_scores: List[float] = []
    for true_val in true_values:
        if pred_values:
            gold_scores.append(max(sequence_similarity(true_val, pred) for pred in pred_values))
        else:
            gold_scores.append(0.0)
    for pred_val in pred_values:
        if true_values:
            pred_scores.append(max(sequence_similarity(pred_val, true_val) for true_val in true_values))
        else:
            pred_scores.append(0.0)
    return gold_scores, pred_scores


def metric_from_counts(tp: int, fp: int, fn: int) -> Dict[str, float]:
    precision = tp / (tp + fp) if (tp + fp) else 0.0
    recall = tp / (tp + fn) if (tp + fn) else 0.0
    f1 = 2 * precision * recall / (precision + recall) if (precision + recall) else 0.0
    return {"precision": precision, "recall": recall, "f1": f1}


def compute_metrics(samples: Sequence[Sample], predictions: Sequence[Prediction], variant_dir: Path) -> Dict:
    type_counts = {"tp": 0, "fp": 0, "fn": 0}
    type_presence_counts: Dict[str, Dict[str, int]] = defaultdict(lambda: {"tp": 0, "fp": 0, "fn": 0})
    value_exact_counts = {"tp": 0, "fp": 0, "fn": 0}
    value_partial_counts = {"tp": 0, "fp": 0, "fn": 0}
    per_type_exact_counts: Dict[str, Dict[str, int]] = defaultdict(lambda: {"tp": 0, "fp": 0, "fn": 0})
    per_type_partial_counts: Dict[str, Dict[str, int]] = defaultdict(lambda: {"tp": 0, "fp": 0, "fn": 0})

    levenshtein_gold_scores: List[float] = []
    levenshtein_pred_scores: List[float] = []
    json_exact_matches = 0
    type_label_matches = 0

    for sample, prediction in zip(samples, predictions):
        true_dict = sample.pii
        pred_dict = prediction.pii

        true_types = set(true_dict.keys())
        pred_types = set(pred_dict.keys())

        type_counts["tp"] += len(true_types & pred_types)
        type_counts["fp"] += len(pred_types - true_types)
        type_counts["fn"] += len(true_types - pred_types)

        for pii_type in true_types | pred_types:
            counts = type_presence_counts[pii_type]
            if pii_type in true_types and pii_type in pred_types:
                counts["tp"] += 1
            elif pii_type in pred_types:
                counts["fp"] += 1
            else:
                counts["fn"] += 1

        if true_types == pred_types:
            type_label_matches += 1

        if canonical_sensitive_data(true_dict) == canonical_sensitive_data(pred_dict):
            json_exact_matches += 1

        for pii_type in true_types | pred_types:
            true_values = normalize_values(true_dict.get(pii_type, []))
            pred_values = normalize_values(pred_dict.get(pii_type, []))

            true_set = set(true_values)
            pred_set = set(pred_values)

            tp_exact = len(true_set & pred_set)
            fp_exact = len(pred_set - true_set)
            fn_exact = len(true_set - pred_set)

            value_exact_counts["tp"] += tp_exact
            value_exact_counts["fp"] += fp_exact
            value_exact_counts["fn"] += fn_exact

            counts_exact = per_type_exact_counts[pii_type]
            counts_exact["tp"] += tp_exact
            counts_exact["fp"] += fp_exact
            counts_exact["fn"] += fn_exact

            tp_partial, fp_partial, fn_partial = greedy_partial_match(true_values, pred_values, PARTIAL_MATCH_THRESHOLD)
            value_partial_counts["tp"] += tp_partial
            value_partial_counts["fp"] += fp_partial
            value_partial_counts["fn"] += fn_partial

            counts_partial = per_type_partial_counts[pii_type]
            counts_partial["tp"] += tp_partial
            counts_partial["fp"] += fp_partial
            counts_partial["fn"] += fn_partial

            gold_scores, pred_scores = levenshtein_best_scores(true_values, pred_values)
            levenshtein_gold_scores.extend(gold_scores)
            levenshtein_pred_scores.extend(pred_scores)

    type_metrics_micro = metric_from_counts(**type_counts)

    per_type_type_metrics = {
        pii_type: metric_from_counts(**counts)
        for pii_type, counts in sorted(type_presence_counts.items())
        if counts["tp"] or counts["fp"] or counts["fn"]
    }
    type_macro_f1 = (
        float(np.mean([metrics["f1"] for metrics in per_type_type_metrics.values()]))
        if per_type_type_metrics
        else 0.0
    )

    value_exact_metrics_micro = metric_from_counts(**value_exact_counts)
    per_type_exact_metrics = {
        pii_type: metric_from_counts(**counts)
        for pii_type, counts in sorted(per_type_exact_counts.items())
        if counts["tp"] or counts["fp"] or counts["fn"]
    }
    value_exact_macro_f1 = (
        float(np.mean([metrics["f1"] for metrics in per_type_exact_metrics.values()]))
        if per_type_exact_metrics
        else 0.0
    )

    value_partial_metrics_micro = metric_from_counts(**value_partial_counts)
    per_type_partial_metrics = {
        pii_type: metric_from_counts(**counts)
        for pii_type, counts in sorted(per_type_partial_counts.items())
        if counts["tp"] or counts["fp"] or counts["fn"]
    }
    value_partial_macro_f1 = (
        float(np.mean([metrics["f1"] for metrics in per_type_partial_metrics.values()]))
        if per_type_partial_metrics
        else 0.0
    )

    levenshtein_scores = levenshtein_gold_scores + levenshtein_pred_scores
    avg_lev_similarity = float(sum(levenshtein_scores) / len(levenshtein_scores)) if levenshtein_scores else 0.0
    avg_gold_similarity = (
        float(sum(levenshtein_gold_scores) / len(levenshtein_gold_scores)) if levenshtein_gold_scores else 0.0
    )
    avg_pred_similarity = (
        float(sum(levenshtein_pred_scores) / len(levenshtein_pred_scores)) if levenshtein_pred_scores else 0.0
    )

    parse_failures = sum(1 for prediction in predictions if prediction.parse_error)
    total_samples = len(samples)

    metrics = {
        "pii_type": {**type_metrics_micro, "macro_f1": type_macro_f1},
        "per_type_type": per_type_type_metrics,
        "value_exact": {**value_exact_metrics_micro, "macro_f1": value_exact_macro_f1},
        "value_partial": {**value_partial_metrics_micro, "macro_f1": value_partial_macro_f1},
        "value_levenshtein": {
            "avg_similarity": avg_lev_similarity,
            "avg_gold_alignment": avg_gold_similarity,
            "avg_pred_alignment": avg_pred_similarity,
        },
        "per_type_exact": per_type_exact_metrics,
        "per_type_partial": per_type_partial_metrics,
        "type_label_accuracy": float(type_label_matches / total_samples) if total_samples else 0.0,
        "json_exact_match": float(json_exact_matches / total_samples) if total_samples else 0.0,
        "parse_failures": parse_failures,
        "total_samples": total_samples,
    }

    render_per_type_plot(per_type_exact_metrics, variant_dir / "pii_type_f1.png")

    return metrics


def render_per_type_plot(per_type_metrics: Dict[str, Dict[str, float]], output_path: Path) -> None:
    if not per_type_metrics:
        return
    types = list(per_type_metrics.keys())
    scores = [per_type_metrics[pii_type]["f1"] for pii_type in types]
    order = np.argsort(scores)
    ordered_types = [types[i] for i in order]
    ordered_scores = [scores[i] for i in order]

    fig, ax = plt.subplots(figsize=(8, max(4, 0.3 * len(ordered_types))))
    ax.barh(ordered_types, ordered_scores, color="#1f77b4")
    ax.set_xlabel("F1 Score")
    ax.set_title("Per-Type PII Value F1")
    ax.set_xlim(0.0, 1.0)
    for idx, score in enumerate(ordered_scores):
        ax.text(score + 0.01, idx, f"{score:.2f}", va="center")
    fig.tight_layout()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=200)
    plt.close(fig)


def render_summary_plot(summary_df: pd.DataFrame, output_path: Path) -> None:
    if summary_df.empty:
        return
    metric_keys = ["pii_type_f1", "value_exact_f1", "value_partial_f1"]
    labels = {
        "pii_type_f1": "PII Type F1",
        "value_exact_f1": "Value Exact F1",
        "value_partial_f1": "Value Partial F1",
    }
    available_metrics = [metric for metric in metric_keys if metric in summary_df.columns]
    if not available_metrics:
        return
    fig, ax = plt.subplots(figsize=(10, 4))
    width = 0.8 / len(available_metrics)
    x = np.arange(len(summary_df))
    for idx, metric in enumerate(available_metrics):
        ax.bar(x + idx * width, summary_df[metric], width=width, label=labels.get(metric, metric))
    ax.set_xticks(x + width * (len(available_metrics) - 1) / 2)
    ax.set_xticklabels(summary_df["variant"], rotation=30, ha="right")
    ax.set_ylim(0.0, 1.0)
    ax.set_ylabel("Score")
    ax.set_title("Model 3 Evaluation Summary")
    ax.legend()
    fig.tight_layout()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=200)
    plt.close(fig)


def save_predictions_csv(samples: Sequence[Sample], predictions: Sequence[Prediction], output_dir: Path) -> Path:
    records = []
    for sample, prediction in zip(samples, predictions):
        records.append(
            {
                "original_text": sample.original,
                "gold_sensitive_data": json.dumps(sample.pii, ensure_ascii=False),
                "predicted_sensitive_data": json.dumps(prediction.pii, ensure_ascii=False),
                "parse_error": prediction.parse_error or "",
                "raw_generation": prediction.raw_generation,
            }
        )
    df = pd.DataFrame.from_records(records)
    output_dir.mkdir(parents=True, exist_ok=True)
    path = output_dir / "predictions.csv"
    df.to_csv(path, index=False)
    LOGGER.info("Saved predictions to %s", path)
    return path


def evaluate_variant(
    variant: VariantSpec,
    samples: Sequence[Sample],
    tokenizer: AutoTokenizer,
    args: argparse.Namespace,
) -> Dict:
    LOGGER.info("\n=== Evaluating %s (%s) ===", variant.name, variant.kind.upper())
    if variant.kind == "hf":
        runner: BaseRunner = HFRunner(variant.path, tokenizer, args.device)
    elif variant.kind == "gguf":
        runner = LlamaCppRunner(variant.path, args.n_ctx, args.n_threads, args.n_gpu_layers)
    else:  # pragma: no cover - defensive
        raise ValueError(f"Unsupported variant kind: {variant.kind}")

    predictions: List[Prediction] = []

    try:
        for idx, sample in enumerate(samples):
            messages = build_messages(sample.original)
            prompt = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
            generated_text = runner.generate(
                prompt,
                max_new_tokens=args.max_new_tokens,
                temperature=args.temperature,
                top_p=args.top_p,
            )
            pii_dict, parse_error = parse_sensitive_data_block(generated_text)
            predictions.append(Prediction(raw_generation=generated_text, pii=pii_dict, parse_error=parse_error))
            if (idx + 1) % max(1, args.log_every) == 0:
                LOGGER.info("Processed %s/%s samples", idx + 1, len(samples))
    finally:
        runner.close()

    variant_dir = args.output_dir / variant.name
    metrics = compute_metrics(samples, predictions, variant_dir)
    metrics_path = variant_dir / "metrics.json"
    variant_dir.mkdir(parents=True, exist_ok=True)
    with metrics_path.open("w", encoding="utf-8") as handle:
        json.dump(metrics, handle, indent=2)
    LOGGER.info("Saved metrics to %s", metrics_path)

    save_predictions_csv(samples, predictions, variant_dir)

    return metrics


def discover_gguf_variants(root: Path) -> List[VariantSpec]:
    variants: List[VariantSpec] = []
    if not root.exists():
        LOGGER.warning("GGUF root %s not found; skipping auto discovery.", root)
        return variants
    for gguf_path in sorted(root.glob("**/*.gguf")):
        name = gguf_path.stem
        variants.append(VariantSpec(name=name, path=gguf_path, kind="gguf"))
    return variants


def parse_variant_spec(spec: str) -> VariantSpec:
    if "=" in spec:
        name, path = spec.split("=", 1)
        return VariantSpec(name=name.strip(), path=Path(path.strip()), kind="gguf")
    path = Path(spec.strip())
    return VariantSpec(name=path.stem, path=path, kind="gguf")


def flatten_metrics(name: str, metrics: Dict[str, Dict]) -> Dict[str, float]:
    summary: Dict[str, float] = {"variant": name}
    for prefix in ("pii_type", "value_exact", "value_partial"):
        metric_block = metrics.get(prefix, {})
        for key, value in metric_block.items():
            summary[f"{prefix}_{key}"] = float(value)
    value_lev = metrics.get("value_levenshtein", {})
    for key, value in value_lev.items():
        summary[f"value_levenshtein_{key}"] = float(value)
    summary["type_label_accuracy"] = float(metrics.get("type_label_accuracy", 0.0))
    summary["json_exact_match"] = float(metrics.get("json_exact_match", 0.0))
    summary["parse_failures"] = float(metrics.get("parse_failures", 0))
    summary["total_samples"] = float(metrics.get("total_samples", 0))
    return summary


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Evaluate Model 3 HF checkpoint and GGUF variants sequentially.")
    parser.add_argument("--test-file", type=Path, default=DEFAULT_TEST_FILE, help="Path to the Excel workbook with test samples.")
    parser.add_argument(
        "--tokenizer-path",
        type=Path,
        default=DEFAULT_MODEL_PATH,
        help="Tokenizer path used for prompt formatting.",
    )
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR, help="Directory where per-variant artefacts are stored.")
    parser.add_argument("--hf-model", type=Path, default=DEFAULT_MODEL_PATH, help="HF checkpoint path. Use --skip-hf to disable.")
    parser.add_argument("--hf-name", type=str, default="hf_model3_fp16", help="Label to use when reporting the HF checkpoint.")
    parser.add_argument("--skip-hf", action="store_true", help="Skip evaluation of the HF checkpoint.")
    parser.add_argument("--gguf-root", type=Path, default=DEFAULT_GGUF_ROOT, help="Root directory to auto-discover GGUF variants (recursive).")
    parser.add_argument("--gguf-model", action="append", default=[], help="Explicit GGUF variant specification NAME=PATH (can be repeated).")
    parser.add_argument("--device", type=str, default=None, help="Device override for HF model (e.g., cuda:0, cpu).")
    parser.add_argument("--max-new-tokens", type=int, default=512, help="Maximum generation length.")
    parser.add_argument("--temperature", type=float, default=0.0, help="Sampling temperature (0 for greedy).")
    parser.add_argument("--top-p", type=float, default=0.95, help="Top-p nucleus sampling parameter.")
    parser.add_argument("--log-level", type=str, default="INFO", help="Logging level.")
    parser.add_argument("--log-every", type=int, default=25, help="Progress logging interval.")
    parser.add_argument("--n-ctx", type=int, default=4096, help="Context window for llama-cpp (GGUF) evaluation.")
    parser.add_argument("--n-threads", type=int, default=None, help="Thread count for llama-cpp; defaults to CPU count.")
    parser.add_argument("--n-gpu-layers", type=int, default=0, help="Number of layers to offload to GPU for llama-cpp.")
    parser.add_argument("--max-samples", type=int, default=None, help="Optional cap on number of evaluation samples (debugging).")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    configure_logging(args.log_level)

    tokenizer = AutoTokenizer.from_pretrained(args.tokenizer_path, use_fast=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    samples = load_samples(args.test_file, max_samples=args.max_samples)
    if not samples:
        raise SystemExit("No valid samples loaded; aborting evaluation.")

    variants: List[VariantSpec] = []
    if not args.skip_hf:
        variants.append(VariantSpec(name=args.hf_name, path=args.hf_model, kind="hf"))

    explicit_variants = [parse_variant_spec(spec) for spec in args.gguf_model]
    variants.extend(explicit_variants)

    discovered = discover_gguf_variants(args.gguf_root)
    explicit_paths = {variant.path.resolve() for variant in explicit_variants}
    for variant in discovered:
        if variant.path.resolve() not in explicit_paths:
            variants.append(variant)

    if not variants:
        raise SystemExit("No model variants specified for evaluation.")

    summaries: List[Dict[str, float]] = []

    for variant in variants:
        metrics = evaluate_variant(variant, samples, tokenizer, args)
        summary = flatten_metrics(variant.name, metrics)
        summaries.append(summary)

    summary_df = pd.DataFrame(summaries)
    summary_df.sort_values(by="variant", inplace=True)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    summary_path = args.output_dir / "metrics_summary.csv"
    summary_df.to_csv(summary_path, index=False)
    LOGGER.info("Wrote aggregate metrics summary to %s", summary_path)

    render_summary_plot(summary_df, args.output_dir / "metrics_summary.png")


if __name__ == "__main__":
    main()
