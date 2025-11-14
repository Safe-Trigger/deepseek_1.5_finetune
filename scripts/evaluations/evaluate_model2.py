#!/usr/bin/env python3
"""Evaluate the fine-tuned Model 2 checkpoint on the anonymization task.

The script runs the HF checkpoint against the held-out testing dataset and
computes metrics for the three sub-tasks present in the training data:

1. Need Anonymization (binary classification):
   - Accuracy, Precision, Recall, F1 (positive label = "Yes").
   - ROC-AUC using log-likelihoods of "Yes" vs "No" computed via teacher forcing.

2. Anonymized Text (generation quality):
   - SacreBLEU, ROUGE-L, and BERTScore.
   - Heuristic PII precision/recall scores to estimate residual sensitive data.

3. Anonymization Techniques (multi-label classification):
   - Exact-match accuracy across technique sets.
   - Macro F1 using multi-label binarisation.
   - Confusion matrix visualisation for the canonical technique labels.

Outputs include a metrics JSON file, per-sample prediction table, and confusion
matrix plot under the chosen output directory.
"""

from __future__ import annotations

import argparse
import csv
import json
import logging
import math
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from bert_score import score as bert_score
from sacrebleu import corpus_bleu
from rouge_score import rouge_scorer
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_recall_fscore_support,
    roc_auc_score,
)
from sklearn.preprocessing import MultiLabelBinarizer
from transformers import AutoModelForCausalLM, AutoTokenizer

LOGGER = logging.getLogger("eval_model2")

DEFAULT_TEST_FILE = Path("dataset/testing/testing_dataset.xlsx")
DEFAULT_MODEL_PATH = Path("models/finetuned/deepseek-r1-1p5b-model2")
DEFAULT_TOKENIZER_PATH = DEFAULT_MODEL_PATH
DEFAULT_OUTPUT_DIR = Path("reports/model2_evaluation")

NEED_RE = re.compile(r"Need\s+Anonymization\s*:\s*(Yes|No)", re.IGNORECASE)
ANON_RE = re.compile(r"Anonymized\s+Text\s*:\s*(.*?)(?:\n\s*[A-Z][A-Za-z\s]+:\s*|\Z)", re.IGNORECASE | re.DOTALL)
TECH_RE = re.compile(r"Techniques\s*:\s*(.*)", re.IGNORECASE)

RETRY_PROMPT = (
    "Your previous response did not follow the required format. Reply again using exactly three lines:\n"
    "Need Anonymization: <Yes or No>\n"
    "Anonymized Text: <text, empty if 'No'>\n"
    "Techniques: <comma-separated canonical technique labels or None>\n"
    "Do not include any additional commentary, numbering, or markdown."
)

TECH_ALIASES = {
    "generalisation": "Generalization",
    "generalization": "Generalization",
    "generalization)": "Generalization",
    "pseudonymisation": "Pseudonymise",
    "pseudonymization": "Pseudonymise",
    "pseudonymise": "Pseudonymise",
    "pseudonymise)": "Pseudonymise",
    "masking": "Masking",
    "masking)": "Masking",
    "none": "None",
    "combination": "Combination",
}

PII_PATTERNS = [
    re.compile(r"[a-z0-9_.+-]+@[a-z0-9-]+\.[a-z0-9-.]+", re.IGNORECASE),
    re.compile(r"\b(?:\+?\d[\d\s().-]{6,}\d)\b"),
    re.compile(r"\b(?:\d{1,3}\.){3}\d{1,3}\b"),
    re.compile(r"\b[A-Z]{2,}\d{2,}[A-Z0-9]*\b"),
    re.compile(r"\b\d{4,}\b"),
]


@dataclass
class Sample:
    """Single evaluation record."""

    text: str
    need: str
    anonymized: str
    techniques: List[str]


@dataclass
class Prediction:
    """Container for model outputs and derived scores."""

    need_pred: str
    need_prob_yes: float
    anonymized_pred: str
    techniques_pred: List[str]
    raw_generation: str
    parse_error: Optional[str]


class StreamingPredictionWriter:
    """Writes prediction rows to CSV incrementally as evaluation progresses."""

    FIELDNAMES = [
        "original_text",
        "need_true",
        "need_pred",
        "need_prob_yes",
        "anonymized_true",
        "anonymized_pred",
        "techniques_true",
        "techniques_pred",
        "parse_error",
        "raw_generation",
    ]

    def __init__(self, output_path: Path) -> None:
        output_path.parent.mkdir(parents=True, exist_ok=True)
        self.output_path = output_path
        self._file = output_path.open("w", encoding="utf-8", newline="")
        self._writer = csv.DictWriter(self._file, fieldnames=self.FIELDNAMES)
        self._writer.writeheader()
        self._file.flush()

    def write(self, sample: Sample, prediction: Prediction) -> None:
        row = {
            "original_text": sample.text,
            "need_true": sample.need,
            "need_pred": prediction.need_pred,
            "need_prob_yes": prediction.need_prob_yes,
            "anonymized_true": sample.anonymized,
            "anonymized_pred": prediction.anonymized_pred,
            "techniques_true": " | ".join(sample.techniques),
            "techniques_pred": " | ".join(prediction.techniques_pred),
            "parse_error": prediction.parse_error or "",
            "raw_generation": prediction.raw_generation,
        }
        self._writer.writerow(row)
        self._file.flush()

    def close(self) -> None:
        self._file.close()

    def __enter__(self) -> "StreamingPredictionWriter":
        return self

    def __exit__(self, exc_type, exc, tb) -> None:  # pragma: no cover - resource cleanup
        self.close()


def configure_logging(level: str) -> None:
    logging.basicConfig(level=getattr(logging, level.upper(), logging.INFO), format="%(levelname)s: %(message)s")


def normalise_need(value: str) -> str:
    text = (value or "").strip().lower()
    if text.startswith("y"):
        return "Yes"
    if text.startswith("n"):
        return "No"
    raise ValueError(f"Unexpected Need Anonymization value: {value}")


def split_techniques(value: str) -> List[str]:
    if value is None:
        return ["None"]
    cleaned = value.strip()
    if not cleaned:
        return ["None"]
    parts = re.split(r",|/|\band\b", cleaned, flags=re.IGNORECASE)
    canonical: List[str] = []
    for part in parts:
        token = part.strip().strip(".;:")
        if not token:
            continue
        key = token.lower()
        canonical.append(TECH_ALIASES.get(key, token.title()))
    if not canonical:
        return ["None"]
    return canonical


def canonical_label(items: Iterable[str]) -> str:
    unique = sorted({item.strip() for item in items if item and item.strip()})
    if not unique:
        return "None"
    return " + ".join(unique)


def extract_pii_tokens(text: str) -> set[str]:
    tokens: set[str] = set()
    for pattern in PII_PATTERNS:
        for match in pattern.findall(text or ""):
            tokens.add(match.strip())
    return tokens


def load_samples(test_file: Path, max_samples: Optional[int] = None) -> List[Sample]:
    df = pd.read_excel(test_file)
    required_columns = {"Original", "Need Anonymization", "Improved Prompt", "Anonymization Technique"}
    missing = required_columns - set(df.columns)
    if missing:
        raise ValueError(f"Testing workbook missing columns: {sorted(missing)}")

    samples: List[Sample] = []
    for _, row in df.iterrows():
        original = str(row["Original"]).strip()
        if not original:
            continue
        need = normalise_need(str(row["Need Anonymization"]))
        improved = str(row["Improved Prompt"]).strip()
        techniques_raw = str(row["Anonymization Technique"]) if not pd.isna(row["Anonymization Technique"]) else "None"
        techniques = split_techniques(techniques_raw)
        samples.append(Sample(text=original, need=need, anonymized=improved, techniques=techniques))
        if max_samples and len(samples) >= max_samples:
            break
    LOGGER.info("Loaded %s samples from %s", len(samples), test_file)
    return samples


def build_messages(text: str) -> List[Dict[str, str]]:
    system_msg = (
        "You are an evaluation assistant. Respond using the following exact template with no extra commentary, bullet points, or explanations:\n"
        "Need Anonymization: <Yes or No>\n"
        "Anonymized Text: <text, can be empty if 'No'>\n"
        "Techniques: <comma-separated canonical technique labels or None>"
    )
    prompt = (
        "Analyze the following text, determine if anonymization is required, and if so, provide the anonymized version and the techniques applied. "
        "Only respond with the exact template described by the system instruction.\n\n"
        f"Text: {text.strip()}"
    )
    return [
        {"role": "system", "content": system_msg},
        {"role": "user", "content": prompt},
    ]


def parse_generation(text: str) -> Tuple[str, str, List[str], Optional[str]]:
    errors: List[str] = []

    need_match = NEED_RE.search(text)
    if need_match:
        need = need_match.group(1).title()
    else:
        need = "No"
        errors.append("Missing 'Need Anonymization:' line")

    anon_match = ANON_RE.search(text)
    if anon_match:
        anonymized = anon_match.group(1).strip()
    else:
        anonymized = ""
        errors.append("Missing 'Anonymized Text:' line")

    tech_match = TECH_RE.search(text)
    if tech_match:
        technique_text = tech_match.group(1).strip()
        techniques = split_techniques(technique_text)
    else:
        techniques = ["None"]
        errors.append("Missing 'Techniques:' line")

    parse_error = "; ".join(errors) if errors else None
    return need, anonymized, techniques, parse_error


def teacher_forced_log_prob(
    model: AutoModelForCausalLM,
    tokenizer: AutoTokenizer,
    base_prompt: str,
    continuation: str,
    device: torch.device,
) -> float:
    """Compute log-probability of the continuation given the prompt via teacher forcing."""
    prompt_ids = tokenizer(base_prompt, return_tensors="pt")["input_ids"].to(device)
    full_text = base_prompt + continuation
    full_ids = tokenizer(full_text, return_tensors="pt")["input_ids"].to(device)
    with torch.no_grad():
        outputs = model(full_ids)
        logits = outputs.logits[:, :-1, :]
        log_probs = F.log_softmax(logits, dim=-1)
    prompt_len = prompt_ids.shape[1]
    seq = full_ids[0]
    log_prob = 0.0
    for pos in range(prompt_len, len(seq)):
        token_id = seq[pos]
        log_prob += float(log_probs[0, pos - 1, token_id])
    return log_prob


def compute_need_probability(
    model: AutoModelForCausalLM,
    tokenizer: AutoTokenizer,
    base_prompt: str,
    device: torch.device,
) -> float:
    """Return the model's probability of the answer being Yes based on first-line completion."""
    yes_log_prob = teacher_forced_log_prob(model, tokenizer, base_prompt, "Need Anonymization: Yes\n", device)
    no_log_prob = teacher_forced_log_prob(model, tokenizer, base_prompt, "Need Anonymization: No\n", device)
    max_log_prob = max(yes_log_prob, no_log_prob)
    probs = np.exp([yes_log_prob - max_log_prob, no_log_prob - max_log_prob])
    prob_yes = float(probs[0] / probs.sum())
    return prob_yes


def generate_structured_output(
    samples_messages: Sequence[Dict[str, str]],
    model: AutoModelForCausalLM,
    tokenizer: AutoTokenizer,
    device: torch.device,
    args: argparse.Namespace,
) -> Tuple[str, str, str, List[str], Optional[str]]:
    messages = [dict(message) for message in samples_messages]
    parse_error: Optional[str] = None
    for attempt in range(args.max_retries + 1):
        prompt = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        inputs = tokenizer(prompt, return_tensors="pt").to(device)
        with torch.no_grad():
            output_ids = model.generate(
                **inputs,
                max_new_tokens=args.max_new_tokens,
                temperature=args.temperature,
                top_p=args.top_p,
                do_sample=args.temperature > 0.0,
                pad_token_id=tokenizer.eos_token_id,
            )
        generated_ids = output_ids[0, inputs["input_ids"].shape[1] :]
        text = tokenizer.decode(generated_ids, skip_special_tokens=True)
        need_pred, anonymized_pred, techniques_pred, parse_error = parse_generation(text)
        if not parse_error:
            return text, need_pred, anonymized_pred, techniques_pred, parse_error
        if attempt == args.max_retries:
            return text, need_pred, anonymized_pred, techniques_pred, parse_error
        messages.append({"role": "assistant", "content": text})
        messages.append({"role": "user", "content": RETRY_PROMPT})
    return "", "No", [], "Unexpected generation loop"  # pragma: no cover - defensive


def evaluate(
    samples: Sequence[Sample],
    model: AutoModelForCausalLM,
    tokenizer: AutoTokenizer,
    device: torch.device,
    args: argparse.Namespace,
    prediction_writer: Optional[StreamingPredictionWriter] = None,
) -> Tuple[List[Prediction], List[float]]:
    predictions: List[Prediction] = []
    prob_yes_scores: List[float] = []

    for idx, sample in enumerate(samples):
        messages = build_messages(sample.text)
        base_prompt = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)

        prob_yes = compute_need_probability(model, tokenizer, base_prompt, device)
        prob_yes_scores.append(prob_yes)

        text, need_pred, anonymized_pred, techniques_pred, parse_error = generate_structured_output(
            messages, model, tokenizer, device, args
        )

        prediction = Prediction(
            need_pred=need_pred,
            need_prob_yes=prob_yes,
            anonymized_pred=anonymized_pred,
            techniques_pred=techniques_pred,
            raw_generation=text,
            parse_error=parse_error,
        )

        predictions.append(prediction)
        if prediction_writer:
            prediction_writer.write(sample, prediction)

        if prediction.parse_error:
            LOGGER.warning("Sample %s parse error after retries: %s", idx, prediction.parse_error)

        if (idx + 1) % max(1, args.log_every) == 0:
            LOGGER.info("Processed %s/%s samples", idx + 1, len(samples))

    return predictions, prob_yes_scores


def compute_classification_metrics(true: List[str], pred: List[str], prob_yes: List[float]) -> Dict[str, float]:
    y_true = [1 if label == "Yes" else 0 for label in true]
    y_pred = [1 if label == "Yes" else 0 for label in pred]

    accuracy = accuracy_score(y_true, y_pred)
    precision, recall, f1, _ = precision_recall_fscore_support(y_true, y_pred, pos_label=1, average="binary", zero_division=0)

    metrics = {
        "accuracy": float(accuracy),
        "precision": float(precision),
        "recall": float(recall),
        "f1": float(f1),
    }

    if len(set(y_true)) > 1:
        try:
            roc_auc = roc_auc_score(y_true, prob_yes)
            metrics["roc_auc"] = float(roc_auc)
        except ValueError:
            LOGGER.warning("ROC-AUC could not be computed (insufficient variation).")
    else:
        LOGGER.warning("ROC-AUC skipped because ground truth is single-class.")

    return metrics


def compute_text_metrics(references: List[str], predictions: List[str], args: argparse.Namespace) -> Dict[str, Dict[str, float]]:
    bleu_score = corpus_bleu(predictions, [references], smooth_method="exp")

    rouge = rouge_scorer.RougeScorer(["rougeL"], use_stemmer=True)
    rouge_scores = [rouge.score(ref, pred)["rougeL"] for ref, pred in zip(references, predictions)]
    rouge_precision = float(np.mean([score.precision for score in rouge_scores]))
    rouge_recall = float(np.mean([score.recall for score in rouge_scores]))
    rouge_f = float(np.mean([score.fmeasure for score in rouge_scores]))

    P, R, F = bert_score(predictions, references, lang=args.bert_lang, rescale_with_baseline=True)
    bert_metrics = {
        "precision": float(P.mean().item() if hasattr(P.mean(), "item") else P.mean()),
        "recall": float(R.mean().item() if hasattr(R.mean(), "item") else R.mean()),
        "f1": float(F.mean().item() if hasattr(F.mean(), "item") else F.mean()),
    }

    return {
        "sacrebleu": {"score": float(bleu_score.score)},
        "rouge_l": {"precision": rouge_precision, "recall": rouge_recall, "f1": rouge_f},
        "bertscore": bert_metrics,
    }


def pii_scores(originals: List[str], references: List[str], predictions: List[str]) -> Dict[str, Dict[str, float]]:
    def aggregate(texts: List[str]) -> List[set[str]]:
        return [extract_pii_tokens(text) for text in texts]

    orig_tokens = aggregate(originals)
    ref_tokens = aggregate(references)
    pred_tokens = aggregate(predictions)

    def compute_precision_recall(token_sets: List[set[str]]) -> Tuple[float, float]:
        precisions: List[float] = []
        recalls: List[float] = []
        for orig, tokens in zip(orig_tokens, token_sets):
            if not orig:
                continue
            precision = 1.0 if not tokens else float(len(tokens - orig) == 0)
            fn = len(orig & tokens)
            recall = float((len(orig) - fn) / len(orig))
            precisions.append(precision)
            recalls.append(recall)
        return (
            float(np.mean(precisions)) if precisions else math.nan,
            float(np.mean(recalls)) if recalls else math.nan,
        )

    ref_precision, ref_recall = compute_precision_recall(ref_tokens)
    pred_precision, pred_recall = compute_precision_recall(pred_tokens)

    def _safe(value: float) -> Optional[float]:
        return None if math.isnan(value) else value

    return {
        "reference": {"precision": _safe(ref_precision), "recall": _safe(ref_recall)},
        "prediction": {"precision": _safe(pred_precision), "recall": _safe(pred_recall)},
    }


def technique_metrics(true_sets: List[List[str]], pred_sets: List[List[str]], output_dir: Path) -> Dict[str, float]:
    exact_match = float(np.mean([set(t) == set(p) for t, p in zip(true_sets, pred_sets)]))

    mlb = MultiLabelBinarizer()
    y_true = mlb.fit_transform(true_sets)
    y_pred = mlb.transform(pred_sets)
    macro_f1 = f1_score(y_true, y_pred, average="macro", zero_division=0)

    true_labels = [canonical_label(t) for t in true_sets]
    pred_labels = [canonical_label(p) for p in pred_sets]
    labels = sorted(set(true_labels) | set(pred_labels))
    cm = confusion_matrix(true_labels, pred_labels, labels=labels)

    fig, ax = plt.subplots(figsize=(max(6, 0.6 * len(labels)), max(6, 0.6 * len(labels))))
    im = ax.imshow(cm, interpolation="nearest", cmap=plt.cm.Blues)
    ax.figure.colorbar(im, ax=ax)
    ax.set(
        xticks=np.arange(cm.shape[1]),
        yticks=np.arange(cm.shape[0]),
        xticklabels=labels,
        yticklabels=labels,
        ylabel="True Label",
        xlabel="Predicted Label",
        title="Anonymization Technique Confusion Matrix",
    )
    plt.setp(ax.get_xticklabels(), rotation=45, ha="right", rotation_mode="anchor")

    thresh = cm.max() / 2.0 if cm.size else 0.0
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            ax.text(j, i, format(cm[i, j], "d"), ha="center", va="center", color="white" if cm[i, j] > thresh else "black")

    output_dir.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig_path = output_dir / "technique_confusion_matrix.png"
    fig.savefig(fig_path, dpi=200)
    plt.close(fig)
    LOGGER.info("Saved confusion matrix to %s", fig_path)

    return {
        "exact_match_accuracy": exact_match,
        "macro_f1": float(macro_f1),
        "labels": labels,
        "confusion_matrix_path": str(fig_path),
    }


def save_predictions(
    samples: Sequence[Sample],
    predictions: Sequence[Prediction],
    output_dir: Path,
) -> Path:
    records = []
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
                "parse_error": pred.parse_error or "",
                "raw_generation": pred.raw_generation,
            }
        )
    df = pd.DataFrame.from_records(records)
    output_dir.mkdir(parents=True, exist_ok=True)
    path = output_dir / "predictions.parquet"
    df.to_parquet(path, index=False)
    LOGGER.info("Saved per-sample predictions to %s", path)
    return path


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Evaluate Model 2 finetuned checkpoint on anonymization testing dataset.")
    parser.add_argument("--test-file", type=Path, default=DEFAULT_TEST_FILE, help="Path to the Excel workbook with test samples.")
    parser.add_argument("--model-path", type=Path, default=DEFAULT_MODEL_PATH, help="Path to the finetuned HF checkpoint.")
    parser.add_argument("--tokenizer-path", type=Path, default=DEFAULT_TOKENIZER_PATH, help="Tokenizer path (defaults to model directory).")
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR, help="Base directory to store metrics and artefacts.")
    parser.add_argument(
        "--variant-name",
        type=str,
        default="hf_fp16",
        help="Name of the model variant being evaluated (used to create subdirectory).",
    )
    parser.add_argument("--device", type=str, default=None, help="Device override (e.g., cuda:0, cpu).")
    parser.add_argument("--max-new-tokens", type=int, default=256, help="Maximum generation length for evaluation.")
    parser.add_argument("--temperature", type=float, default=0.0, help="Sampling temperature (0 for greedy).")
    parser.add_argument("--top-p", type=float, default=0.95, help="Top-p nucleus sampling parameter.")
    parser.add_argument("--bert-lang", type=str, default="en", help="Language code for BERTScore baseline.")
    parser.add_argument("--log-level", type=str, default="INFO", help="Logging level.")
    parser.add_argument("--log-every", type=int, default=25, help="Log progress every N samples.")
    parser.add_argument("--max-retries", type=int, default=2, help="Number of retries if the model response is unstructured.")
    parser.add_argument("--max-samples", type=int, default=None, help="Optional limit on number of samples to evaluate.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    configure_logging(args.log_level)

    samples = load_samples(args.test_file, max_samples=args.max_samples)
    if not samples:
        raise SystemExit("No valid samples loaded; aborting evaluation.")

    tokenizer = AutoTokenizer.from_pretrained(args.tokenizer_path, use_fast=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    device = torch.device(args.device) if args.device else torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch_dtype = torch.bfloat16 if device.type == "cuda" and torch.cuda.is_bf16_supported() else (torch.float16 if device.type == "cuda" else torch.float32)

    LOGGER.info("Loading model from %s to %s (dtype=%s)", args.model_path, device, torch_dtype)
    model = AutoModelForCausalLM.from_pretrained(args.model_path, torch_dtype=torch_dtype)
    model.to(device)
    model.eval()

    final_output_dir = args.output_dir / args.variant_name
    final_output_dir.mkdir(parents=True, exist_ok=True)

    prediction_csv_path = final_output_dir / "predictions.csv"
    LOGGER.info("Streaming per-sample predictions to %s", prediction_csv_path)
    with StreamingPredictionWriter(prediction_csv_path) as prediction_writer:
        predictions, prob_yes_scores = evaluate(samples, model, tokenizer, device, args, prediction_writer)

    need_true = [sample.need for sample in samples]
    need_pred = [pred.need_pred for pred in predictions]
    anonymized_true = [sample.anonymized for sample in samples]
    anonymized_pred = [pred.anonymized_pred for pred in predictions]
    techniques_true = [sample.techniques for sample in samples]
    techniques_pred = [pred.techniques_pred for pred in predictions]

    need_metrics = compute_classification_metrics(need_true, need_pred, prob_yes_scores)
    text_metrics = compute_text_metrics(anonymized_true, anonymized_pred, args)
    pii_metric = pii_scores([s.text for s in samples], anonymized_true, anonymized_pred)
    technique_metric = technique_metrics(techniques_true, techniques_pred, final_output_dir)

    metrics = {
        "need_anonymization": need_metrics,
        "anonymized_text": text_metrics,
        "pii_sanitisation": pii_metric,
        "anonymization_techniques": technique_metric,
    }

    metrics_path = final_output_dir / "metrics.json"
    with metrics_path.open("w", encoding="utf-8") as handle:
        json.dump(metrics, handle, indent=2)
    LOGGER.info("Saved metrics to %s", metrics_path)

    predictions_path = save_predictions(samples, predictions, final_output_dir)

    LOGGER.info("Evaluation complete.\nNeed Anonymization: %s\nAnonymized Text (BLEU): %.3f\nTechniques Macro F1: %.3f",
                need_metrics.get("f1", float("nan")),
                text_metrics["sacrebleu"]["score"],
                technique_metric.get("macro_f1", float("nan")))
    LOGGER.info("Artefacts written to %s (predictions: %s)", args.output_dir, predictions_path)


if __name__ == "__main__":
    main()
