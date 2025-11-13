#!/usr/bin/env python3
"""Evaluate Method 2 Model 2 checkpoints on single-output anonymization data."""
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
from nltk.translate.bleu_score import SmoothingFunction, corpus_bleu
from rouge_score import rouge_scorer
from sklearn.metrics import accuracy_score, precision_recall_fscore_support
from transformers import AutoModelForCausalLM, AutoTokenizer, LogitsProcessor, LogitsProcessorList

PROJECT_ROOT = Path(__file__).resolve().parents[3]
DEFAULT_DATASET_PATH = PROJECT_ROOT / "dataset" / "testing" / "testing_dataset.xlsx"
if str(PROJECT_ROOT) not in sys.path:
    sys.path.append(str(PROJECT_ROOT))

from method2_finetuning.common.constants import (
    SINGLE_OUTPUT_SYSTEM_PROMPT,
    SINGLE_OUTPUT_USER_PROMPT,
)
from method2_finetuning.common.utils import ensure_special_tokens

LOGGER = logging.getLogger("method2_eval_model2")

try:
    from bert_score import score as bert_score
except ImportError:  # pragma: no cover - optional dependency
    bert_score = None


def configure_logging(level: str) -> None:
    logging.basicConfig(level=getattr(logging, level.upper(), logging.INFO), format="%(levelname)s: %(message)s")

try:
    from llama_cpp import Llama  # type: ignore
except ImportError:  # pragma: no cover
    Llama = None


@dataclass
class Sample:
    system_prompt: str
    user_prompt: str
    target_text: str
    need_true: str
    original_text: str
    metadata: Dict[str, object]


@dataclass
class Variant:
    name: str
    kind: str  # "hf" or "gguf"
    path: Path


SHEET_AREA_MAP = {
    "medical & demographic pii": "health",
    "location & contact info": "personal",
    "financial & identification info": "finance",
    "employment education & social c": "career",
    "internal document prompts": "legal",
}


def normalise_sheet_name(sheet_name: str) -> str:
    cleaned = sheet_name.strip()
    return " ".join(cleaned.split())


def normalize_text(text: str) -> str:
    return re.sub(r"\s+", " ", text.strip())


class BaseRunner:
    def generate_batch(self, prompts: Sequence[str], max_new_tokens: int, temperature: float, top_p: float) -> List[str]:
        raise NotImplementedError

    def close(self) -> None:  # pragma: no cover - cleanup hook
        return None


class BanTokensProcessor(LogitsProcessor):
    def __init__(self, banned_token_ids: Sequence[int]) -> None:
        self.banned_token_ids = list(banned_token_ids)

    def __call__(self, input_ids: torch.LongTensor, scores: torch.FloatTensor) -> torch.FloatTensor:
        for token_id in self.banned_token_ids:
            if 0 <= token_id < scores.shape[1]:
                scores[:, token_id] = -1e9
        return scores


class HFRunner(BaseRunner):
    def __init__(
        self,
        model_path: Path,
        tokenizer: AutoTokenizer,
        device: Optional[str],
        force_prefix_id: Optional[int],
        banned_token_ids: Optional[List[int]],
        num_beams: int,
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
        self.force_words_ids = [[force_prefix_id]] if force_prefix_id is not None else None
        self.banned_token_ids = banned_token_ids
        if num_beams < 1:
            raise ValueError("num_beams must be >= 1")
        self.num_beams = num_beams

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
            force_words_ids=self.force_words_ids,
            logits_processor=processors if len(processors) > 0 else None,
        )
        if self.num_beams > 1:
            generate_kwargs["num_beams"] = self.num_beams
        with torch.no_grad():
            output = self.model.generate(
                **inputs,
                **generate_kwargs,
            )
        generations: List[str] = []
        for idx in range(len(prompts)):
            start = prompt_lengths[idx].item()
            generated_ids = output[idx, start:]
            generations.append(self.tokenizer.decode(generated_ids, skip_special_tokens=False))
        return generations

    def close(self) -> None:  # pragma: no cover
        del self.model


class GGUFRunner(BaseRunner):
    def __init__(self, model_path: Path, n_ctx: int, n_threads: Optional[int], n_gpu_layers: int) -> None:
        if Llama is None:
            raise RuntimeError("llama-cpp-python is required for GGUF evaluation")
        self.llama = Llama(
            model_path=str(model_path),
            n_ctx=n_ctx,
            n_threads=n_threads or None,
            n_gpu_layers=n_gpu_layers,
            logits_all=False,
            embedding=False,
        )

    def generate_batch(self, prompts: Sequence[str], max_new_tokens: int, temperature: float, top_p: float) -> List[str]:
        outputs: List[str] = []
        for prompt in prompts:
            response = self.llama.create_completion(
                prompt=prompt,
                max_tokens=max_new_tokens,
                temperature=temperature,
                top_p=top_p,
                stop=["</s>", "<|im_end|>"],
            )
            outputs.append(response["choices"][0]["text"].strip())
        return outputs

def load_samples(dataset_path: Path) -> List[Sample]:
    suffix = dataset_path.suffix.lower()
    if suffix == ".jsonl":
        return load_samples_from_jsonl(dataset_path)
    if suffix in {".xlsx", ".xls"}:
        return load_samples_from_excel(dataset_path)
    raise SystemExit(f"Unsupported dataset format for {dataset_path}")


def load_samples_from_jsonl(dataset_path: Path) -> List[Sample]:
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
                LOGGER.debug("Row %s missing metadata.original; using assistant text as fallback", line_no)
                original_text = assistant_msg.get("content", "")

            need_value = metadata.get("need")
            if not need_value:
                need_value = "Yes" if normalize_text(assistant_msg["content"]) != normalize_text(original_text) else "No"
                metadata.setdefault("computed_need", need_value)

            user_prompt = user_msg["content"] if user_msg else SINGLE_OUTPUT_USER_PROMPT.format(text=original_text)
            system_prompt = system_msg["content"] if system_msg else SINGLE_OUTPUT_SYSTEM_PROMPT

            samples.append(
                Sample(
                    system_prompt=system_prompt,
                    user_prompt=user_prompt,
                    target_text=assistant_msg["content"],
                    need_true=need_value,
                    original_text=original_text,
                    metadata=metadata,
                )
            )

    LOGGER.info("Loaded %s samples from %s", len(samples), dataset_path)
    return samples


def load_samples_from_excel(dataset_path: Path) -> List[Sample]:
    workbook = pd.ExcelFile(dataset_path)
    samples: List[Sample] = []

    def clean_text(value: object) -> str:
        if value is None:
            return ""
        try:
            if pd.isna(value):  # type: ignore[arg-type]
                return ""
        except Exception:  # pragma: no cover - defensive
            pass
        return str(value).strip()

    for raw_sheet in workbook.sheet_names:
        normalized = normalise_sheet_name(raw_sheet).lower()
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

            user_prompt = SINGLE_OUTPUT_USER_PROMPT.format(text=original)
            samples.append(
                Sample(
                    system_prompt=SINGLE_OUTPUT_SYSTEM_PROMPT,
                    user_prompt=user_prompt,
                    target_text=anonymized_text,
                    need_true=need_value,
                    original_text=original,
                    metadata=metadata,
                )
            )

        LOGGER.info("Loaded %s rows from sheet '%s' (area=%s)", len(frame.index), raw_sheet, area)

    LOGGER.info("Parsed %s samples from %s", len(samples), dataset_path)
    if not samples:
        raise SystemExit(f"No samples available from {dataset_path}")
    return samples


def build_messages(sample: Sample) -> List[Dict[str, str]]:
    return [
        {"role": "system", "content": sample.system_prompt or SINGLE_OUTPUT_SYSTEM_PROMPT},
        {"role": "user", "content": sample.user_prompt},
    ]


def prepare_tokenizer(model_path: Path | str) -> AutoTokenizer:
    tokenizer = AutoTokenizer.from_pretrained(model_path, use_fast=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    ensure_special_tokens(tokenizer)
    return tokenizer


def render_prompt(tokenizer: AutoTokenizer, messages: List[Dict[str, str]]) -> str:
    prompt = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    # The default Qwen/DeepSeek template injects a trailing <think> token when generation is requested.
    # Our fine-tuning corpus never included this prefix, so we strip it to keep the context aligned.
    if prompt.endswith("<think>"):
        prompt = prompt[: -len("<think>")]
    return prompt


def evaluate_variant(
    variant: Variant,
    samples: Sequence[Sample],
    tokenizer: AutoTokenizer,
    args: argparse.Namespace,
) -> Dict[str, float]:
    LOGGER.info("Evaluating %s (%s)", variant.name, variant.kind.upper())
    force_prefix_id: Optional[int] = None
    if not args.disable_force_prefix and args.force_prefix_token:
        try:
            force_token_id = int(args.force_prefix_token)
        except ValueError:
            force_token_id = tokenizer.convert_tokens_to_ids(args.force_prefix_token)
        if force_token_id is None or force_token_id < 0:
            LOGGER.warning("Could not resolve force prefix token %s; disabling forced prefix.", args.force_prefix_token)
        else:
            force_prefix_id = force_token_id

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

    if variant.kind == "hf":
        runner: BaseRunner = HFRunner(variant.path, tokenizer, args.device, force_prefix_id, banned_token_ids, args.num_beams)
    else:
        runner = GGUFRunner(variant.path, args.n_ctx, args.n_threads, args.n_gpu_layers)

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
        "matches_original",
        "metadata_json",
    ]

    true_need_bools: List[bool] = []
    pred_need_bools: List[bool] = []
    target_texts: List[str] = []
    predicted_texts: List[str] = []

    with csv_path.open("w", encoding="utf-8", newline="") as csv_file:
        writer = csv.DictWriter(csv_file, fieldnames=fieldnames)
        writer.writeheader()
        csv_file.flush()
        os.fsync(csv_file.fileno())

        try:
            for start in range(0, len(samples), args.batch_size):
                batch_samples = samples[start : start + args.batch_size]
                prompts = []
                for sample in batch_samples:
                    messages = build_messages(sample)
                    prompts.append(render_prompt(tokenizer, messages))

                generations = runner.generate_batch(prompts, args.max_new_tokens, args.temperature, args.top_p)

                for sample, generation in zip(batch_samples, generations):
                    normalized_generation = generation
                    eos_token = tokenizer.eos_token or ""
                    if eos_token:
                        normalized_generation = normalized_generation.replace(eos_token, "")
                    normalized_generation = normalized_generation.replace("<|im_end|>", "")
                    stripped_generation = normalized_generation.strip()
                    normalized_prediction = normalize_text(stripped_generation)
                    normalized_original = normalize_text(sample.original_text)
                    need_pred_bool = normalized_prediction != normalized_original
                    need_pred_label = "Yes" if need_pred_bool else "No"

                    true_need_bools.append(sample.need_true.strip().lower() == "yes")
                    pred_need_bools.append(need_pred_bool)
                    target_texts.append(sample.target_text)
                    predicted_texts.append(stripped_generation)

                    record = {
                        "system_prompt": sample.system_prompt,
                        "user_prompt": sample.user_prompt,
                        "need_true": sample.need_true,
                        "need_pred": need_pred_label,
                        "original_text": sample.original_text,
                        "target_text": sample.target_text,
                        "model_output": stripped_generation,
                        "matches_original": str(not need_pred_bool),
                        "metadata_json": json.dumps(sample.metadata),
                    }
                    writer.writerow(record)
                    csv_file.flush()
                    os.fsync(csv_file.fileno())

                processed = start + len(batch_samples)
                if processed % max(1, args.log_every) == 0 or processed == len(samples):
                    LOGGER.info("Processed %s/%s samples", processed, len(samples))
        finally:
            csv_file.flush()
            os.fsync(csv_file.fileno())
            runner.close()

    if not true_need_bools:
        raise SystemExit("No samples processed; aborting metrics computation")

    true_need_array = [bool(val) for val in true_need_bools]
    pred_need_array = [bool(val) for val in pred_need_bools]

    accuracy = accuracy_score(true_need_array, pred_need_array)
    precision, recall, f1, _ = precision_recall_fscore_support(
        true_need_array,
        pred_need_array,
        average="binary",
        zero_division=0,
    )

    references = [[normalize_text(text).split()] for text in target_texts]
    hypotheses = [normalize_text(text).split() for text in predicted_texts]
    smoothing = SmoothingFunction().method1
    bleu_score = corpus_bleu(references, hypotheses, smoothing_function=smoothing) if references else 0.0

    rouge = rouge_scorer.RougeScorer(["rougeL"], use_stemmer=True)
    rouge_l_scores = [rouge.score(normalize_text(ref), normalize_text(pred))["rougeL"].fmeasure for ref, pred in zip(target_texts, predicted_texts)]
    rouge_l = sum(rouge_l_scores) / len(rouge_l_scores) if rouge_l_scores else 0.0

    bert_metrics = {"precision": None, "recall": None, "f1": None}
    if bert_score is not None:
        bert_device = args.device if args.device else ("cuda" if torch.cuda.is_available() else "cpu")
        try:
            bert_precision, bert_recall, bert_f1 = bert_score(
                predicted_texts,
                target_texts,
                lang="en",
                device=bert_device,
            )
            bert_metrics = {
                "precision": float(bert_precision.mean().item()),
                "recall": float(bert_recall.mean().item()),
                "f1": float(bert_f1.mean().item()),
            }
        except Exception as exc:  # pragma: no cover - diagnostics
            LOGGER.warning("Failed to compute BERTScore: %s", exc)
    else:
        LOGGER.warning("bert-score not installed; skipping semantic similarity metric")

    metrics = {
        "need_accuracy": float(accuracy),
        "need_precision": float(precision),
        "need_recall": float(recall),
        "need_f1": float(f1),
        "bleu": float(bleu_score),
        "rougeL_f": float(rouge_l),
        "bert_precision": bert_metrics["precision"],
        "bert_recall": bert_metrics["recall"],
        "bert_f1": bert_metrics["f1"],
        "total_samples": float(len(true_need_array)),
    }

    with (output_dir / "metrics.json").open("w", encoding="utf-8") as handle:
        json.dump(metrics, handle, indent=2)
    LOGGER.info("Saved metrics to %s", output_dir)
    return metrics


def discover_variants(args: argparse.Namespace) -> List[Variant]:
    variants: List[Variant] = []
    if not args.skip_hf:
        variants.append(Variant(name=args.hf_name, kind="hf", path=args.hf_model))
    for spec in args.gguf_model:
        if "=" in spec:
            name, path = spec.split("=", 1)
            variants.append(Variant(name=name.strip(), kind="gguf", path=Path(path.strip())))
        else:
            path = Path(spec.strip())
            variants.append(Variant(name=path.stem, kind="gguf", path=path))
    if args.gguf_root and args.gguf_root.exists():
        for gguf_path in sorted(args.gguf_root.glob("*.gguf")):
            if not any(variant.path.resolve() == gguf_path.resolve() for variant in variants):
                variants.append(Variant(name=gguf_path.stem, kind="gguf", path=gguf_path))
    return variants


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, default=DEFAULT_DATASET_PATH, help="Method 2 dataset used for evaluation (JSONL or XLSX).")
    parser.add_argument("--output-dir", type=Path, default=Path("reports/method2/model2"), help="Directory for evaluation artefacts.")
    parser.add_argument("--hf-model", type=Path, default=Path("models/method2/model2"), help="HF checkpoint directory.")
    parser.add_argument("--hf-name", type=str, default="hf_method2_model2", help="Display name for HF checkpoint.")
    parser.add_argument("--skip-hf", action="store_true", help="Skip HF checkpoint evaluation.")
    parser.add_argument("--gguf-root", type=Path, default=None, help="Directory containing GGUF files (optional).")
    parser.add_argument("--gguf-model", action="append", default=[], help="Explicit GGUF model specs NAME=PATH (repeatable).")
    parser.add_argument("--device", type=str, default=None, help="Device override for HF evaluation (e.g. cuda:0).")
    parser.add_argument("--max-new-tokens", type=int, default=512)
    parser.add_argument("--batch-size", type=int, default=8, help="Batch size for batched HF generation.")
    parser.add_argument("--temperature", type=float, default=0.0)
    parser.add_argument("--top-p", type=float, default=0.95)
    parser.add_argument("--num-beams", type=int, default=1, help="Beam size for decoding (set >1 to enable beam search).")
    parser.add_argument("--n-ctx", type=int, default=4096)
    parser.add_argument("--n-threads", type=int, default=None)
    parser.add_argument("--n-gpu-layers", type=int, default=0)
    parser.add_argument("--log-level", type=str, default="INFO")
    parser.add_argument("--log-every", type=int, default=20)
    parser.add_argument("--system-prompt", type=str, default=None, help="Override system prompt for evaluation.")
    parser.add_argument(
        "--force-prefix-token",
        type=str,
    default=None,
    help="Optional token (string or id) to force as the first generated symbol.",
    )
    parser.add_argument(
        "--disable-force-prefix",
        action="store_true",
        help="Disable forced prefix token logic during generation.",
    )
    parser.add_argument(
        "--ban-token",
        action="append",
        default=["<think>"],
        help="Token(s) (string or id) to ban during generation. Repeatable.",
    )
    parser.add_argument(
        "--allow-thinking",
        action="store_true",
        help="Allow chain-of-thought tokens such as <think> by clearing the ban list.",
    )
    args = parser.parse_args()

    configure_logging(args.log_level)

    if args.allow_thinking:
        args.ban_token = []

    samples = load_samples(args.dataset)
    if not samples:
        raise SystemExit("No samples found in dataset")

    if args.system_prompt:
        LOGGER.info("Overriding system prompt for all samples")
        for sample in samples:
            sample.system_prompt = args.system_prompt

    args.output_dir.mkdir(parents=True, exist_ok=True)

    tokenizer = prepare_tokenizer(args.hf_model if args.hf_model.exists() else args.hf_model.as_posix())

    variants = discover_variants(args)
    if not variants:
        raise SystemExit("No variants configured for evaluation")

    summary_records = []
    for variant in variants:
        metrics = evaluate_variant(variant, samples, tokenizer, args)
        summary = {"variant": variant.name}
        summary.update(metrics)
        summary_records.append(summary)

    summary_df = pd.DataFrame.from_records(summary_records)
    summary_df.to_csv(args.output_dir / "metrics_summary.csv", index=False)
    LOGGER.info("Evaluation completed; summary written to %s", args.output_dir / "metrics_summary.csv")


if __name__ == "__main__":
    main()
