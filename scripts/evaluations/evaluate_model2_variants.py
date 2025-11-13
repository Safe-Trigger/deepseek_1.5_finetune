#!/usr/bin/env python3
"""Evaluate Model 2 HF checkpoint and GGUF variants sequentially.

This utility reuses the rich metrics implemented for the fine-tuned Model 2
checkpoint (classification, generation quality, PII heuristics, technique
classification) and applies them to a set of model variants one after another.

Supported variants:
- HF checkpoints loaded via transformers (default: models/finetuned/...model2)
- GGUF weights served through llama-cpp-python (auto-discovered under a root)

For every variant the script writes:
- metrics.json            : full metric payload
- predictions.csv         : per-sample outputs (including raw generations)
- technique_confusion_matrix.png (from technique metrics helper)

Additionally, a metrics_summary.csv aggregates headline numbers across all
variants to simplify comparison.
"""

from __future__ import annotations

import argparse
import json
import logging
import math
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence

import numpy as np
import pandas as pd
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.append(str(PROJECT_ROOT))

from scripts.evaluations.evaluate_model2 import (
    Prediction,
    Sample,
    build_messages,
    compute_classification_metrics,
    compute_text_metrics,
    load_samples,
    parse_generation,
    pii_scores,
    teacher_forced_log_prob,
    technique_metrics,
)

LOGGER = logging.getLogger("eval_model2_variants")

try:
    from llama_cpp import Llama  # type: ignore
except ImportError:  # pragma: no cover - optional dependency
    Llama = None

DEFAULT_TEST_FILE = Path("dataset/testing/testing_dataset.xlsx")
DEFAULT_MODEL_PATH = Path("models/finetuned/deepseek-r1-1p5b-model2")
DEFAULT_GGUF_ROOT = Path("models/inference/deepseek-r1-1p5b-model2/gguf")
DEFAULT_OUTPUT_DIR = Path("reports/model2_multivariant_evaluation")


@dataclass
class VariantSpec:
    """Descriptor for a model variant to evaluate."""

    name: str
    path: Path
    kind: str  # "hf" or "gguf"


class BaseRunner:
    """Shared interface for HF and GGUF backends."""

    def compute_need_probability(self, base_prompt: str) -> float:
        raise NotImplementedError

    def generate(self, base_prompt: str, max_new_tokens: int, temperature: float, top_p: float) -> str:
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

    def compute_need_probability(self, base_prompt: str) -> float:
        return compute_need_probability_hf(self.model, self.tokenizer, base_prompt, self.device)

    def generate(self, base_prompt: str, max_new_tokens: int, temperature: float, top_p: float) -> str:
        inputs = self.tokenizer(base_prompt, return_tensors="pt").to(self.device)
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
        tokenizer: AutoTokenizer,
        n_ctx: int,
        n_threads: Optional[int],
        n_gpu_layers: int,
    ) -> None:
        if Llama is None:
            raise RuntimeError("llama-cpp-python is required to evaluate GGUF variants. Install with `pip install llama-cpp-python`." )
        self.tokenizer = tokenizer
        self.llama = Llama(
            model_path=str(model_path),
            n_ctx=n_ctx,
            n_threads=n_threads or None,
            n_gpu_layers=n_gpu_layers,
            logits_all=True,
            embedding=False,
            use_mlock=False,
        )
        eos = tokenizer.eos_token or ""
        stops = {token for token in (eos, "<|im_end|>", "</s>") if token}
        self.stop_sequences: Optional[List[str]] = sorted(stops) if stops else None

    def _tokenize(self, text: str, add_bos: bool) -> List[int]:
        return self.llama.tokenize(text.encode("utf-8"), add_bos=add_bos, special=False)

    @staticmethod
    def _log_softmax_row(row: np.ndarray) -> np.ndarray:
        row = row.astype(np.float64)
        max_logit = np.max(row)
        if math.isinf(max_logit):
            max_logit = 0.0
        stable = row - max_logit
        logsum = max_logit + np.log(np.exp(stable).sum())
        return row - logsum

    def _teacher_forced_log_prob(self, base_prompt: str, continuation: str) -> float:
        self.llama.reset()
        prompt_tokens = self._tokenize(base_prompt, add_bos=True)
        cont_tokens = self._tokenize(continuation, add_bos=False)
        if not cont_tokens:
            return 0.0
        self.llama.eval(prompt_tokens)
        log_prob = 0.0
        for token in cont_tokens:
            if self.llama.n_tokens == 0:
                raise RuntimeError("llama-cpp state unexpectedly empty while computing log-probabilities.")
            logits = self.llama.scores[self.llama.n_tokens - 1]
            log_probs = self._log_softmax_row(logits)
            log_prob += float(log_probs[token])
            self.llama.eval([token])
        return log_prob

    def compute_need_probability(self, base_prompt: str) -> float:
        yes_log_prob = self._teacher_forced_log_prob(base_prompt, "Need Anonymization: Yes\n")
        no_log_prob = self._teacher_forced_log_prob(base_prompt, "Need Anonymization: No\n")
        max_log_prob = max(yes_log_prob, no_log_prob)
        probs = np.exp([yes_log_prob - max_log_prob, no_log_prob - max_log_prob])
        return float(probs[0] / probs.sum())

    def generate(self, base_prompt: str, max_new_tokens: int, temperature: float, top_p: float) -> str:
        self.llama.reset()
        response = self.llama.create_completion(
            prompt=base_prompt,
            max_tokens=max_new_tokens,
            temperature=temperature,
            top_p=top_p,
            stop=self.stop_sequences,
        )
        return response["choices"][0]["text"].strip()

    def close(self) -> None:  # pragma: no cover - resource cleanup
        del self.llama


def compute_need_probability_hf(
    model: AutoModelForCausalLM,
    tokenizer: AutoTokenizer,
    base_prompt: str,
    device: torch.device,
) -> float:
    yes_log_prob = teacher_forced_log_prob(model, tokenizer, base_prompt, "Need Anonymization: Yes\n", device)
    no_log_prob = teacher_forced_log_prob(model, tokenizer, base_prompt, "Need Anonymization: No\n", device)
    max_log_prob = max(yes_log_prob, no_log_prob)
    probs = np.exp([yes_log_prob - max_log_prob, no_log_prob - max_log_prob])
    return float(probs[0] / probs.sum())


def save_predictions_csv(
    samples: Sequence[Sample],
    predictions: Sequence[Prediction],
    output_dir: Path,
) -> Path:
    records: List[Dict[str, str]] = []
    for sample, pred in zip(samples, predictions):
        records.append(
            {
                "original_text": sample.text,
                "need_true": sample.need,
                "need_pred": pred.need_pred,
                "need_prob_yes": pred.need_prob_yes,
                "anonymized_true": sample.anonymized,
                "anonymized_pred": pred.anonymized_pred,
                "techniques_true": " | ".join(sample.techniques),
                "techniques_pred": " | ".join(pred.techniques_pred),
                "raw_generation": pred.raw_generation,
            }
        )
    df = pd.DataFrame.from_records(records)
    output_dir.mkdir(parents=True, exist_ok=True)
    path = output_dir / "predictions.csv"
    df.to_csv(path, index=False)
    LOGGER.info("Saved predictions to %s", path)
    return path


def flatten_metrics(name: str, metrics: Dict[str, Dict]) -> Dict[str, float]:
    summary: Dict[str, float] = {"variant": name}
    need = metrics.get("need_anonymization", {})
    for key, value in need.items():
        if isinstance(value, (int, float)):
            summary[f"need_{key}"] = float(value)
    text = metrics.get("anonymized_text", {})
    sacrebleu = text.get("sacrebleu", {})
    if isinstance(sacrebleu, dict) and "score" in sacrebleu:
        summary["sacrebleu"] = float(sacrebleu["score"])
    rouge = text.get("rouge_l", {})
    if isinstance(rouge, dict):
        for key, value in rouge.items():
            summary[f"rouge_l_{key}"] = float(value)
    bert = text.get("bertscore", {})
    if isinstance(bert, dict):
        for key, value in bert.items():
            summary[f"bertscore_{key}"] = float(value)
    pii = metrics.get("pii_sanitisation", {})
    prediction = pii.get("prediction", {}) if isinstance(pii, dict) else {}
    if isinstance(prediction, dict):
        for key, value in prediction.items():
            if value is not None:
                summary[f"pii_pred_{key}"] = float(value)
    techniques = metrics.get("anonymization_techniques", {})
    for key, value in techniques.items():
        if key in {"exact_match_accuracy", "macro_f1"}:
            summary[f"techniques_{key}"] = float(value)
    return summary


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


def configure_logging(level: str) -> None:
    logging.basicConfig(level=getattr(logging, level.upper(), logging.INFO), format="%(levelname)s: %(message)s")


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
        runner = LlamaCppRunner(variant.path, tokenizer, args.n_ctx, args.n_threads, args.n_gpu_layers)
    else:  # pragma: no cover - defensive
        raise ValueError(f"Unsupported variant kind: {variant.kind}")

    predictions: List[Prediction] = []
    prob_yes_scores: List[float] = []

    try:
        for idx, sample in enumerate(samples):
            messages = build_messages(sample.text)
            base_prompt = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
            prob_yes = runner.compute_need_probability(base_prompt)
            prob_yes_scores.append(prob_yes)
            generated_text = runner.generate(
                base_prompt,
                max_new_tokens=args.max_new_tokens,
                temperature=args.temperature,
                top_p=args.top_p,
            )
            need_pred, anonymized_pred, techniques_pred = parse_generation(generated_text)
            predictions.append(
                Prediction(
                    need_pred=need_pred,
                    need_prob_yes=prob_yes,
                    anonymized_pred=anonymized_pred,
                    techniques_pred=techniques_pred,
                    raw_generation=generated_text,
                )
            )
            if (idx + 1) % max(1, args.log_every) == 0:
                LOGGER.info("Processed %s/%s samples", idx + 1, len(samples))
    finally:
        runner.close()

    need_true = [sample.need for sample in samples]
    need_pred = [pred.need_pred for pred in predictions]
    anonymized_true = [sample.anonymized for sample in samples]
    anonymized_pred = [pred.anonymized_pred for pred in predictions]
    techniques_true = [sample.techniques for sample in samples]
    techniques_pred = [pred.techniques_pred for pred in predictions]

    need_metrics = compute_classification_metrics(need_true, need_pred, prob_yes_scores)
    text_metrics = compute_text_metrics(anonymized_true, anonymized_pred, args)
    pii_metric = pii_scores([s.text for s in samples], anonymized_true, anonymized_pred)
    variant_dir = args.output_dir / variant.name
    technique_metric = technique_metrics(techniques_true, techniques_pred, variant_dir)

    metrics = {
        "need_anonymization": need_metrics,
        "anonymized_text": text_metrics,
        "pii_sanitisation": pii_metric,
        "anonymization_techniques": technique_metric,
    }

    variant_dir.mkdir(parents=True, exist_ok=True)
    metrics_path = variant_dir / "metrics.json"
    with metrics_path.open("w", encoding="utf-8") as handle:
        json.dump(metrics, handle, indent=2)
    LOGGER.info("Saved metrics to %s", metrics_path)

    predictions_path = save_predictions_csv(samples, predictions, variant_dir)
    LOGGER.info("Variant %s evaluation complete (predictions: %s)", variant.name, predictions_path)

    return metrics


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Evaluate Model 2 HF checkpoint and GGUF variants sequentially.")
    parser.add_argument("--test-file", type=Path, default=DEFAULT_TEST_FILE, help="Path to the Excel workbook with test samples.")
    parser.add_argument("--tokenizer-path", type=Path, default=DEFAULT_MODEL_PATH, help="Tokenizer path used for prompt formatting.")
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR, help="Directory where per-variant artefacts are stored.")
    parser.add_argument("--hf-model", type=Path, default=DEFAULT_MODEL_PATH, help="HF checkpoint path. Use --skip-hf to disable.")
    parser.add_argument("--hf-name", type=str, default="hf_fp16", help="Label to use when reporting the HF checkpoint.")
    parser.add_argument("--skip-hf", action="store_true", help="Skip evaluation of the HF checkpoint.")
    parser.add_argument("--gguf-root", type=Path, default=DEFAULT_GGUF_ROOT, help="Root directory to auto-discover GGUF variants (recursive).")
    parser.add_argument("--gguf-model", action="append", default=[], help="Explicit GGUF variant specification NAME=PATH (can be repeated).")
    parser.add_argument("--device", type=str, default=None, help="Device override for HF model (e.g., cuda:0, cpu).")
    parser.add_argument("--max-new-tokens", type=int, default=256, help="Maximum generation length.")
    parser.add_argument("--temperature", type=float, default=0.0, help="Sampling temperature (0 for greedy).")
    parser.add_argument("--top-p", type=float, default=0.95, help="Top-p nucleus sampling parameter.")
    parser.add_argument("--bert-lang", type=str, default="en", help="Language code for BERTScore baseline.")
    parser.add_argument("--log-level", type=str, default="INFO", help="Logging level.")
    parser.add_argument("--log-every", type=int, default=25, help="Progress logging interval.")
    parser.add_argument("--n-ctx", type=int, default=8192, help="Context window for llama-cpp (GGUF) evaluation.")
    parser.add_argument("--n-threads", type=int, default=None, help="Thread count for llama-cpp; defaults to CPU count.")
    parser.add_argument("--n-gpu-layers", type=int, default=0, help="Number of layers to offload to GPU for llama-cpp.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    configure_logging(args.log_level)

    tokenizer = AutoTokenizer.from_pretrained(args.tokenizer_path, use_fast=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    samples = load_samples(args.test_file)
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


if __name__ == "__main__":
    main()
