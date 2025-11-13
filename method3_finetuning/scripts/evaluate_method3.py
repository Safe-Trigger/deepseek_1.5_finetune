#!/usr/bin/env python3
"""Evaluate Method 3 model with clean anonymization metrics."""
from __future__ import annotations

import argparse
import csv
import json
import logging
import os
import re
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Sequence

import pandas as pd
import torch
from sklearn.metrics import accuracy_score, precision_recall_fscore_support
from transformers import AutoModelForCausalLM, AutoTokenizer, LogitsProcessor, LogitsProcessorList

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_DATASET_PATH = PROJECT_ROOT / "dataset" / "testing" / "testing_dataset.xlsx"

if str(PROJECT_ROOT) not in sys.path:
    sys.path.append(str(PROJECT_ROOT))

from method3_finetuning.common.constants import (
    METHOD3_INFERENCE_PROMPT,
    METHOD3_USER_TEMPLATE,
    SHEET_AREA_MAP,
)
from method3_finetuning.common.utils import ensure_special_tokens

LOGGER = logging.getLogger("method3_eval")

# Optional dependencies
try:
    from nltk.translate.bleu_score import SmoothingFunction, corpus_bleu
except ImportError:
    corpus_bleu = None

try:
    from rouge_score import rouge_scorer
except ImportError:
    rouge_scorer = None

try:
    from bert_score import score as bert_score
except ImportError:
    bert_score = None


def configure_logging(level: str) -> None:
    """Configure logging."""
    logging.basicConfig(level=getattr(logging, level.upper(), logging.INFO), format="%(levelname)s: %(message)s")


@dataclass
class Sample:
    """Evaluation sample."""
    system_prompt: str
    user_prompt: str
    target_text: str
    need_true: str
    original_text: str
    metadata: Dict[str, object]


@dataclass
class Variant:
    """Model variant for evaluation."""
    name: str
    kind: str  # "hf" or "gguf"
    path: Path


def normalize_sheet_name(sheet_name: str) -> str:
    """Normalize sheet names."""
    cleaned = sheet_name.strip()
    return " ".join(cleaned.split())


def normalize_text(text: str) -> str:
    """Normalize text for comparison."""
    return re.sub(r"\s+", " ", text.strip())


class BaseRunner:
    """Base class for model runners."""
    def generate_batch(self, prompts: Sequence[str], max_new_tokens: int, temperature: float, top_p: float) -> List[str]:
        raise NotImplementedError

    def close(self) -> None:
        return None


class BanTokensProcessor(LogitsProcessor):
    """Processor to ban specific tokens during generation."""
    def __init__(self, banned_token_ids: Sequence[int]) -> None:
        self.banned_token_ids = list(banned_token_ids)

    def __call__(self, input_ids: torch.LongTensor, scores: torch.FloatTensor) -> torch.FloatTensor:
        for token_id in self.banned_token_ids:
            if 0 <= token_id < scores.shape[1]:
                scores[:, token_id] = -1e9
        return scores


class HFRunner(BaseRunner):
    """HuggingFace model runner."""
    def __init__(
        self,
        model_path: Path,
        tokenizer: AutoTokenizer,
        device: Optional[str],
        banned_token_ids: Optional[List[int]],
    ) -> None:
        self.tokenizer = tokenizer
        self.device = torch.device(device) if device else torch.device("cuda" if torch.cuda.is_available() else "cpu")
        torch_dtype = (
            torch.bfloat16
            if self.device.type == "cuda" and torch.cuda.is_bf16_supported()
            else (torch.float16 if self.device.type == "cuda" else torch.float32)
        )
        LOGGER.info("Loading HF model from %s to %s (dtype=%s)", model_path, self.device, torch_dtype)
        self.model = AutoModelForCausalLM.from_pretrained(model_path, torch_dtype=torch_dtype)
        self.model.to(self.device)
        self.model.eval()
        self.banned_token_ids = banned_token_ids

    def generate_batch(self, prompts: Sequence[str], max_new_tokens: int, temperature: float, top_p: float) -> List[str]:
        if not prompts:
            return []
        
        inputs = self.tokenizer(list(prompts), return_tensors="pt", padding=True).to(self.device)
        prompt_lengths = inputs["attention_mask"].sum(dim=1)
        
        processors = LogitsProcessorList()
        if self.banned_token_ids:
            processors.append(BanTokensProcessor(self.banned_token_ids))
        
        generate_kwargs = dict(
            max_new_tokens=max_new_tokens,
            temperature=temperature,
            top_p=top_p,
            do_sample=temperature > 0.0,
            pad_token_id=self.tokenizer.eos_token_id,
            logits_processor=processors if len(processors) > 0 else None,
        )
        
        with torch.no_grad():
            output = self.model.generate(**inputs, **generate_kwargs)
        
        generations: List[str] = []
        for idx in range(len(prompts)):
            start = prompt_lengths[idx].item()
            generated_ids = output[idx, start:]
            generations.append(self.tokenizer.decode(generated_ids, skip_special_tokens=False))
        
        return generations

    def close(self) -> None:
        del self.model


def load_samples_from_excel(dataset_path: Path) -> List[Sample]:
    """Load samples from Excel dataset."""
    workbook = pd.ExcelFile(dataset_path)
    samples: List[Sample] = []

    def clean_text(value: object) -> str:
        if value is None:
            return ""
        try:
            if pd.isna(value):
                return ""
        except Exception:
            pass
        return str(value).strip()

    for raw_sheet in workbook.sheet_names:
        normalized = normalize_sheet_name(raw_sheet).lower()
        area = SHEET_AREA_MAP.get(normalized, "unknown")
        frame = workbook.parse(raw_sheet)
        column_lookup = {col.lower(): col for col in frame.columns}

        def find_column(*candidates: str) -> Optional[str]:
            for candidate in candidates:
                key = candidate.lower()
                if key in column_lookup:
                    return column_lookup[key]
            return None

        original_col = find_column("Original", "Text", "Input")
        need_col = find_column("Need Anonymization", "Need", "Needs Anonymization")
        anon_col = find_column("Improved Prompt", "Anonymized Text", "Expected Output", "Anonymized Output")
        techniques_col = find_column("Anonymization Technique", "Techniques", "Technique")

        if not original_col or not need_col:
            LOGGER.warning("Skipping sheet '%s' due to missing Original/Need columns", raw_sheet)
            continue

        for _, row in frame.iterrows():
            original = clean_text(row.get(original_col))
            if not original:
                continue

            need_value = clean_text(row.get(need_col)).title()
            if need_value not in {"Yes", "No"}:
                continue

            anonymized_text = clean_text(row.get(anon_col)) if anon_col else ""
            if need_value == "No" or not anonymized_text:
                anonymized_text = original

            metadata = {
                "area": area,
                "sheet": raw_sheet,
                "need": need_value,
                "original": original,
            }
            raw_techniques = clean_text(row.get(techniques_col)) if techniques_col else ""
            if raw_techniques:
                metadata["techniques"] = raw_techniques

            user_prompt = METHOD3_USER_TEMPLATE.format(text=original)
            samples.append(
                Sample(
                    system_prompt=METHOD3_INFERENCE_PROMPT,
                    user_prompt=user_prompt,
                    target_text=anonymized_text,
                    need_true=need_value,
                    original_text=original,
                    metadata=metadata,
                )
            )

        LOGGER.info("Loaded %d rows from sheet '%s' (area=%s)", len(frame.index), raw_sheet, area)

    LOGGER.info("Parsed %d samples from %s", len(samples), dataset_path)
    if not samples:
        raise SystemExit(f"No samples available from {dataset_path}")
    return samples


def load_samples_from_jsonl(dataset_path: Path) -> List[Sample]:
    """Load samples from JSONL dataset."""
    samples: List[Sample] = []
    with dataset_path.open("r", encoding="utf-8") as handle:
        for line_no, line in enumerate(handle, start=1):
            if not line.strip():
                continue
            payload = json.loads(line)
            messages = payload.get("messages", [])
            if not messages:
                raise ValueError(f"Row {line_no} has no messages")

            system_msg = next((msg for msg in messages if msg.get("role") == "system"), None)
            user_msg = next((msg for msg in messages if msg.get("role") == "user"), None)
            assistant_msg = next((msg for msg in messages if msg.get("role") == "assistant"), None)

            if assistant_msg is None:
                raise ValueError(f"Row {line_no} missing assistant turn")

            metadata = {**payload.get("metadata", {}), "source": payload.get("source", "jsonl")}
            original_text = metadata.get("original", "")
            if not original_text:
                LOGGER.debug("Row %s missing metadata.original; using fallback", line_no)
                # Try to extract from user message
                user_content = user_msg["content"] if user_msg else ""
                if "Original: " in user_content:
                    original_text = user_content.split("Original: ", 1)[1]
                else:
                    original_text = assistant_msg.get("content", "")

            need_value = metadata.get("need")
            if not need_value:
                # Infer need from difference between assistant and original
                assistant_content = assistant_msg["content"]
                if "Anonymized: " in assistant_content:
                    assistant_content = assistant_content.split("Anonymized: ", 1)[1]
                need_value = "Yes" if normalize_text(assistant_content) != normalize_text(original_text) else "No"
                metadata.setdefault("computed_need", need_value)

            user_prompt = user_msg["content"] if user_msg else METHOD3_USER_TEMPLATE.format(text=original_text)
            system_prompt = system_msg["content"] if system_msg else METHOD3_INFERENCE_PROMPT
            
            # Extract target text from assistant message
            target_text = assistant_msg["content"]
            if "Anonymized: " in target_text:
                target_text = target_text.split("Anonymized: ", 1)[1]

            samples.append(
                Sample(
                    system_prompt=system_prompt,
                    user_prompt=user_prompt,
                    target_text=target_text,
                    need_true=need_value,
                    original_text=original_text,
                    metadata=metadata,
                )
            )

    LOGGER.info("Loaded %d samples from %s", len(samples), dataset_path)
    return samples


def load_samples(dataset_path: Path) -> List[Sample]:
    """Load samples from dataset file."""
    suffix = dataset_path.suffix.lower()
    if suffix == ".jsonl":
        return load_samples_from_jsonl(dataset_path)
    if suffix in {".xlsx", ".xls"}:
        return load_samples_from_excel(dataset_path)
    raise SystemExit(f"Unsupported dataset format for {dataset_path}")


def build_messages(sample: Sample) -> List[Dict[str, str]]:
    """Build message list for generation."""
    return [
        {"role": "system", "content": sample.system_prompt},
        {"role": "user", "content": sample.user_prompt},
    ]


def prepare_tokenizer(model_path: Path | str) -> AutoTokenizer:
    """Prepare tokenizer with special tokens."""
    tokenizer = AutoTokenizer.from_pretrained(model_path, use_fast=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    ensure_special_tokens(tokenizer)
    return tokenizer


def render_prompt(tokenizer: AutoTokenizer, messages: List[Dict[str, str]]) -> str:
    """Render prompt using chat template."""
    prompt = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    # Remove any trailing thinking tokens
    if prompt.endswith("<think>"):
        prompt = prompt[:-len("<think>")]
    return prompt


def post_process_output(text: str) -> str:
    """
    Post-process model output to remove reasoning traces and extract clean anonymized text.
    This handles various formats the model might output including thinking tags and prefixes.
    """
    original_text = text
    
    # Step 1: Remove thinking tags and content
    # Handle </think> end tags (most important - extract everything after)
    if "</think>" in text:
        text = text.split("</think>")[-1].strip()
    
    # Remove any remaining thinking tags
    text = re.sub(r"</?think>.*?(?:</think>|$)", "", text, flags=re.DOTALL)
    text = re.sub(r"<think>.*", "", text, flags=re.DOTALL)
    
    # Step 2: Remove common reasoning patterns and disclaimers
    text = re.sub(r"(?i)^(here is|final answer:|the answer is:|result:|output:)", "", text).strip()
    text = re.sub(r"(?i)\b(as an ai|i cannot|i am not|i'm not|let me)\b.*", "", text, flags=re.DOTALL).strip()
    
    # Step 3: Extract "Anonymized:" content if present
    if "Anonymized:" in text:
        # Take everything after the last "Anonymized:" occurrence
        parts = text.split("Anonymized:")
        if len(parts) > 1:
            text = parts[-1].strip()
    
    # Step 4: Clean up any remaining artifacts
    # Remove leading/trailing whitespace and newlines
    text = text.strip()
    
    # Remove any trailing reasoning or explanations after the main content
    lines = text.split('\n')
    if len(lines) > 1:
        # Keep only the first substantial line unless it looks incomplete
        first_line = lines[0].strip()
        if len(first_line) > 10 and not first_line.endswith(('because', 'since', 'due to', ',')):
            text = first_line
        else:
            # Try to find the best line that looks like anonymized content
            for line in lines:
                line = line.strip()
                if len(line) > 10 and not line.lower().startswith(('explanation:', 'reason:', 'because')):
                    text = line
                    break
    
    # Step 5: Final cleanup
    text = re.sub(r'\s+', ' ', text).strip()
    
    # If we ended up with empty text, return original but cleaned
    if not text or len(text) < 5:
        LOGGER.warning("Post-processing resulted in very short text, using cleaned original")
        text = re.sub(r'<[^>]*>', '', original_text).strip()
        text = re.sub(r'\s+', ' ', text).strip()
    
    return text


def evaluate_variant(
    variant: Variant,
    samples: Sequence[Sample],
    tokenizer: AutoTokenizer,
    args: argparse.Namespace,
) -> Dict[str, float]:
    """Evaluate a model variant."""
    LOGGER.info("Evaluating %s (%s)", variant.name, variant.kind.upper())
    
    # Setup banned tokens
    banned_token_ids: Optional[List[int]] = None
    if args.ban_token:
        resolved_ids: List[int] = []
        for token in args.ban_token:
            try:
                token_id = int(token)
            except ValueError:
                token_id = tokenizer.convert_tokens_to_ids(token)
            if token_id is None or token_id < 0:
                LOGGER.warning("Could not resolve banned token %s; skipping.", token)
                continue
            resolved_ids.append(token_id)
        banned_token_ids = resolved_ids or None

    # Create runner
    if variant.kind == "hf":
        runner: BaseRunner = HFRunner(variant.path, tokenizer, args.device, banned_token_ids)
    else:
        raise NotImplementedError("GGUF evaluation not implemented for Method 3")

    # Prepare output directory
    output_dir = args.output_dir / variant.name
    output_dir.mkdir(parents=True, exist_ok=True)
    csv_path = output_dir / "predictions.csv"
    
    fieldnames = [
        "system_prompt",
        "user_prompt", 
        "need_true",
        "need_pred",
        "original_text",
        "target_text",
        "model_output",
        "processed_output",
        "matches_original",
        "metadata_json",
    ]

    true_need_bools: List[bool] = []
    pred_need_bools: List[bool] = []
    target_texts: List[str] = []
    predicted_texts: List[str] = []

    # Generate predictions with immediate CSV writing
    with csv_path.open("w", encoding="utf-8", newline="") as csv_file:
        writer = csv.DictWriter(csv_file, fieldnames=fieldnames)
        writer.writeheader()
        csv_file.flush()  # Ensure header is written immediately

        try:
            for start in range(0, len(samples), args.batch_size):
                batch_samples = samples[start : start + args.batch_size]
                prompts = []
                for sample in batch_samples:
                    messages = build_messages(sample)
                    prompts.append(render_prompt(tokenizer, messages))

                # Generate batch predictions
                generations = runner.generate_batch(prompts, args.max_new_tokens, args.temperature, args.top_p)

                # Process each generation immediately
                for sample, generation in zip(batch_samples, generations):
                    # Step 1: Basic cleanup
                    normalized_generation = generation
                    eos_token = tokenizer.eos_token or ""
                    if eos_token:
                        normalized_generation = normalized_generation.replace(eos_token, "")
                    normalized_generation = normalized_generation.replace("<|im_end|>", "")
                    stripped_generation = normalized_generation.strip()
                    
                    # Step 2: Advanced post-processing to remove reasoning/thinking
                    processed_output = post_process_output(stripped_generation)
                    
                    # Step 3: Determine if anonymization was applied
                    normalized_prediction = normalize_text(processed_output)
                    normalized_original = normalize_text(sample.original_text)
                    need_pred_bool = normalized_prediction != normalized_original
                    need_pred_label = "Yes" if need_pred_bool else "No"

                    # Step 4: Store for metrics calculation
                    true_need_bools.append(sample.need_true.strip().lower() == "yes")
                    pred_need_bools.append(need_pred_bool)
                    target_texts.append(sample.target_text)
                    predicted_texts.append(processed_output)

                    # Step 5: Write to CSV immediately
                    record = {
                        "system_prompt": sample.system_prompt,
                        "user_prompt": sample.user_prompt,
                        "need_true": sample.need_true,
                        "need_pred": need_pred_label,
                        "original_text": sample.original_text,
                        "target_text": sample.target_text,
                        "model_output": stripped_generation,
                        "processed_output": processed_output,
                        "matches_original": str(not need_pred_bool),
                        "metadata_json": json.dumps(sample.metadata),
                    }
                    writer.writerow(record)
                    csv_file.flush()  # Force immediate write to disk

                # Log progress
                processed = start + len(batch_samples)
                if processed % max(1, args.log_every) == 0 or processed == len(samples):
                    LOGGER.info("Processed %d/%d samples (CSV updated)", processed, len(samples))
                    
        except Exception as e:
            LOGGER.error("Error during evaluation: %s", e)
            csv_file.flush()  # Ensure partial results are saved
            raise
        finally:
            csv_file.flush()  # Final flush
            runner.close()

    if not true_need_bools:
        raise SystemExit("No samples processed; aborting metrics computation")

    # Compute metrics
    true_need_array = [bool(val) for val in true_need_bools]
    pred_need_array = [bool(val) for val in pred_need_bools]

    accuracy = accuracy_score(true_need_array, pred_need_array)
    precision, recall, f1, _ = precision_recall_fscore_support(
        true_need_array,
        pred_need_array,
        average="binary",
        zero_division=0,
    )

    metrics = {
        "need_accuracy": float(accuracy),
        "need_precision": float(precision),
        "need_recall": float(recall),
        "need_f1": float(f1),
        "total_samples": float(len(true_need_array)),
    }

    # Text similarity metrics (if available)
    if corpus_bleu:
        references = [[normalize_text(text).split()] for text in target_texts]
        hypotheses = [normalize_text(text).split() for text in predicted_texts]
        smoothing = SmoothingFunction().method1
        bleu_score = corpus_bleu(references, hypotheses, smoothing_function=smoothing) if references else 0.0
        metrics["bleu"] = float(bleu_score)
    
    if rouge_scorer:
        rouge = rouge_scorer.RougeScorer(["rougeL"], use_stemmer=True)
        rouge_l_scores = [rouge.score(normalize_text(ref), normalize_text(pred))["rougeL"].fmeasure for ref, pred in zip(target_texts, predicted_texts)]
        rouge_l = sum(rouge_l_scores) / len(rouge_l_scores) if rouge_l_scores else 0.0
        metrics["rougeL_f"] = float(rouge_l)
    
    if bert_score:
        bert_device = args.device if args.device else ("cuda" if torch.cuda.is_available() else "cpu")
        try:
            bert_precision, bert_recall, bert_f1 = bert_score(
                predicted_texts,
                target_texts,
                lang="en",
                device=bert_device,
            )
            metrics.update({
                "bert_precision": float(bert_precision.mean().item()),
                "bert_recall": float(bert_recall.mean().item()),
                "bert_f1": float(bert_f1.mean().item()),
            })
        except Exception as exc:
            LOGGER.warning("Failed to compute BERTScore: %s", exc)

    # Save metrics
    with (output_dir / "metrics.json").open("w", encoding="utf-8") as handle:
        json.dump(metrics, handle, indent=2)
    LOGGER.info("Saved metrics to %s", output_dir)
    return metrics


def main() -> None:
    """Main evaluation function."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, default=DEFAULT_DATASET_PATH, help="Dataset for evaluation (JSONL or XLSX).")
    parser.add_argument("--output-dir", type=Path, default=Path("reports/method3"), help="Directory for evaluation outputs.")
    parser.add_argument("--model-path", type=Path, default=Path("models/method3/model3"), help="Path to trained Method 3 model.")
    parser.add_argument("--model-name", type=str, default="method3_model", help="Display name for model.")
    parser.add_argument("--device", type=str, default=None, help="Device for evaluation (e.g. cuda:0).")
    parser.add_argument("--max-new-tokens", type=int, default=512, help="Maximum new tokens to generate.")
    parser.add_argument("--batch-size", type=int, default=4, help="Batch size for generation (reduced for memory).")
    parser.add_argument("--temperature", type=float, default=0.0, help="Sampling temperature (0.0 for deterministic).")
    parser.add_argument("--top-p", type=float, default=0.95, help="Top-p sampling.")
    parser.add_argument("--log-level", type=str, default="INFO", help="Logging level.")
    parser.add_argument("--log-every", type=int, default=20, help="Log progress every N samples.")
    parser.add_argument(
        "--ban-token",
        action="append",
        default=["<think>"],
        help="Token(s) to ban during generation to prevent reasoning output. Repeatable.",
    )
    parser.add_argument("--force-flush", action="store_true", default=True, help="Force immediate CSV writing.")
    
    args = parser.parse_args()
    configure_logging(args.log_level)

    # Load samples
    samples = load_samples(args.dataset)
    if not samples:
        raise SystemExit("No samples found in dataset")

    # Prepare tokenizer
    tokenizer = prepare_tokenizer(args.model_path)

    # Create variant
    variant = Variant(name=args.model_name, kind="hf", path=args.model_path)
    
    # Evaluate
    args.output_dir.mkdir(parents=True, exist_ok=True)
    metrics = evaluate_variant(variant, samples, tokenizer, args)
    
    # Save summary
    summary_df = pd.DataFrame([{"variant": variant.name, **metrics}])
    summary_df.to_csv(args.output_dir / "metrics_summary.csv", index=False)
    LOGGER.info("Evaluation completed; summary written to %s", args.output_dir / "metrics_summary.csv")


if __name__ == "__main__":
    main()