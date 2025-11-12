#!/usr/bin/env python3
"""Evaluate Method 2 Model 2 checkpoints and GGUF variants on structured SFT data."""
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
from transformers import AutoModelForCausalLM, AutoTokenizer, LogitsProcessor, LogitsProcessorList

PROJECT_ROOT = Path(__file__).resolve().parents[3]
DEFAULT_DATASET_PATH = PROJECT_ROOT / "dataset" / "testing" / "testing_dataset.xlsx"
if str(PROJECT_ROOT) not in sys.path:
    sys.path.append(str(PROJECT_ROOT))

from method2_finetuning.common.constants import DEFAULT_USER_PROMPT, STRICT_SYSTEM_PROMPT, TECHNIQUE_NONE
from method2_finetuning.common.utils import (
    ParsedOutput,
    ensure_special_tokens,
    parse_model_output,
    parse_technique_block,
)

LOGGER = logging.getLogger("method2_eval_model2")

SYSTEM_PROMPT = STRICT_SYSTEM_PROMPT


def configure_logging(level: str) -> None:
    logging.basicConfig(level=getattr(logging, level.upper(), logging.INFO), format="%(levelname)s: %(message)s")

try:
    from llama_cpp import Llama  # type: ignore
except ImportError:  # pragma: no cover
    Llama = None


@dataclass
class Sample:
    user_prompt: str
    need_true: str
    anonymized_true: str
    techniques_true: List[str]
    metadata: Dict[str, object]


@dataclass
class Prediction:
    raw_generation: str
    parsed: Optional[ParsedOutput]
    parse_error: Optional[str]


@dataclass
class Variant:
    name: str
    kind: str  # "hf" or "gguf"
    path: Path


BLOCK_PATTERN = re.compile(
    r"^<\|need\|>.*?<\|endneed\|>\s*<\|anon\|>.*?<\|endanon\|>\s*<\|tech\|>.*?<\|endtech\|>\s*$",
    re.DOTALL,
)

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
            if len(messages) < 2:
                raise ValueError(f"Row {line_no} missing assistant message")
            system_msg = next((msg for msg in messages if msg.get("role") == "system"), None)
            user_msg = next((msg for msg in messages if msg.get("role") == "user"), None)
            assistant_msg = next((msg for msg in messages if msg.get("role") == "assistant"), None)
            if assistant_msg is None:
                raise ValueError(f"Row {line_no} missing assistant turn")
            parsed = parse_model_output(assistant_msg["content"])
            metadata = payload.get("metadata", {})
            original_text = metadata.get("original") or payload.get("original") or ""
            if user_msg is None:
                prompt_text = DEFAULT_USER_PROMPT.format(text=original_text)
            else:
                prompt_text = user_msg["content"]
            if system_msg is not None and system_msg.get("content") != STRICT_SYSTEM_PROMPT:
                LOGGER.debug("Row %s system prompt differs from strict prompt; overriding for evaluation.", line_no)
            sample = Sample(
                user_prompt=prompt_text,
                need_true=parsed.need,
                anonymized_true=parsed.anonymized_text,
                techniques_true=parsed.techniques,
                metadata={**metadata, "source": payload.get("source", "jsonl")},
            )
            samples.append(sample)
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

            if need_value == "No":
                techniques = [TECHNIQUE_NONE]
            else:
                raw_techniques = clean_text(row.get(techniques_col)) if techniques_col else ""
                techniques = parse_technique_block(raw_techniques) if raw_techniques else [TECHNIQUE_NONE]

            user_prompt = DEFAULT_USER_PROMPT.format(text=original)
            samples.append(
                Sample(
                    user_prompt=user_prompt,
                    need_true=need_value,
                    anonymized_true=anonymized_text,
                    techniques_true=techniques,
                    metadata={
                        "area": area,
                        "sheet": raw_sheet,
                        "need": need_value,
                        "techniques": techniques,
                        "original": original,
                    },
                )
            )

        LOGGER.info("Loaded %s rows from sheet '%s' (area=%s)", len(frame.index), raw_sheet, area)

    LOGGER.info("Parsed %s samples from %s", len(samples), dataset_path)
    if not samples:
        raise SystemExit(f"No samples available from {dataset_path}")
    return samples


def build_messages(user_prompt: str, system_prompt: str = SYSTEM_PROMPT) -> List[Dict[str, str]]:
    return [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": user_prompt},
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
    system_prompt: str,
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

    need_matches = 0
    technique_matches = 0
    identity_matches = 0
    parse_success = 0
    block_matches = 0
    need_total = len(samples)
    no_total = sum(1 for sample in samples if sample.need_true.strip().lower() == "no")

    output_dir = args.output_dir / variant.name
    output_dir.mkdir(parents=True, exist_ok=True)
    csv_path = output_dir / "predictions.csv"
    fieldnames = [
        "user_prompt",
        "need_true",
        "need_pred",
        "anonymized_true",
        "anonymized_pred",
        "techniques_true",
        "techniques_pred",
        "raw_generation",
        "parse_error",
    ]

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
                    messages = build_messages(sample.user_prompt, system_prompt)
                    prompts.append(render_prompt(tokenizer, messages))

                generations = runner.generate_batch(prompts, args.max_new_tokens, args.temperature, args.top_p)

                for sample, generation in zip(batch_samples, generations):
                    parse_error = None
                    parsed = None
                    normalized_generation = generation
                    eos_token = tokenizer.eos_token or ""
                    if eos_token:
                        normalized_generation = normalized_generation.replace(eos_token, "")
                    normalized_generation = normalized_generation.replace("<|im_end|>", "")
                    stripped_generation = normalized_generation.strip()
                    if BLOCK_PATTERN.match(stripped_generation):
                        block_matches += 1
                    try:
                        parsed = parse_model_output(stripped_generation)
                        parse_success += 1
                    except Exception as exc:  # pragma: no cover - diagnostics
                        parse_error = str(exc)
                    if parsed:
                        if parsed.need.strip().lower() == sample.need_true.strip().lower():
                            need_matches += 1
                        if set(map(str.lower, parsed.techniques)) == set(map(str.lower, sample.techniques_true)):
                            technique_matches += 1
                        if sample.need_true.strip().lower() == "no" and parsed.anonymized_text.strip() == sample.anonymized_true.strip():
                            identity_matches += 1

                    record = {
                        "user_prompt": sample.user_prompt,
                        "need_true": sample.need_true,
                        "need_pred": parsed.need if parsed else "",
                        "anonymized_true": sample.anonymized_true,
                        "anonymized_pred": parsed.anonymized_text if parsed else "",
                        "techniques_true": " | ".join(sample.techniques_true),
                        "techniques_pred": " | ".join(parsed.techniques) if parsed else "",
                        "raw_generation": stripped_generation,
                        "parse_error": parse_error or "",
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

    df = pd.read_csv(csv_path)
    if (df["need_pred"] == "").all():
        LOGGER.warning("All need_pred values are empty; model outputs may be missing <|need|> block.")
    if (df["parse_error"] != "").any():
        top_errors = df[df["parse_error"] != ""]["parse_error"].value_counts().head(5)
        LOGGER.warning("Top parse errors:\n%s", top_errors.to_string())

    metrics = {
        "need_accuracy": need_matches / need_total if need_total else 0.0,
        "techniques_exact_match": technique_matches / need_total if need_total else 0.0,
        "parse_success_rate": parse_success / need_total if need_total else 0.0,
        "identity_accuracy_no_subset": identity_matches / no_total if no_total else 0.0,
        "block_format_rate": block_matches / need_total if need_total else 0.0,
        "total_samples": float(need_total),
        "no_samples": float(no_total),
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
    parser.add_argument("--num-beams", type=int, default=4, help="Beam size for constrained decoding (set 1 for greedy).")
    parser.add_argument("--n-ctx", type=int, default=4096)
    parser.add_argument("--n-threads", type=int, default=None)
    parser.add_argument("--n-gpu-layers", type=int, default=0)
    parser.add_argument("--log-level", type=str, default="INFO")
    parser.add_argument("--log-every", type=int, default=20)
    parser.add_argument("--system-prompt", type=str, default=SYSTEM_PROMPT, help="Override system prompt for evaluation.")
    parser.add_argument(
        "--strict-only",
        action="store_true",
        help="Replace the evaluation user prompt with only the normalized strict template instructions.",
    )
    parser.add_argument(
        "--force-prefix-token",
        type=str,
        default="<|need|>",
        help="Token (string or id) to force as the first generated symbol. Use --disable-force-prefix to skip.",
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

    args.output_dir.mkdir(parents=True, exist_ok=True)

    tokenizer = prepare_tokenizer(args.hf_model if args.hf_model.exists() else args.hf_model.as_posix())

    variants = discover_variants(args)
    if not variants:
        raise SystemExit("No variants configured for evaluation")

    system_prompt = args.system_prompt
    if args.strict_only:
        LOGGER.info("STRICT ONLY mode enabled: using template instructions as user prompt without task text")

        def strip_to_template(sample: Sample) -> Sample:
            template_prompt = (
                "Anonymize the following text, decide if anonymization is required, and list the techniques used."
                "\n\nText:"
            )
            return Sample(
                user_prompt=template_prompt,
                need_true=sample.need_true,
                anonymized_true=sample.anonymized_true,
                techniques_true=sample.techniques_true,
                metadata=sample.metadata,
            )

        samples = [strip_to_template(sample) for sample in samples]

    summary_records = []
    for variant in variants:
        metrics = evaluate_variant(variant, samples, tokenizer, args, system_prompt)
        summary = {"variant": variant.name}
        summary.update(metrics)
        summary_records.append(summary)

    summary_df = pd.DataFrame.from_records(summary_records)
    summary_df.to_csv(args.output_dir / "metrics_summary.csv", index=False)
    LOGGER.info("Evaluation completed; summary written to %s", args.output_dir / "metrics_summary.csv")


if __name__ == "__main__":
    main()
